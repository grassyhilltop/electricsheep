"""CosmosStream on MLX (Apple Silicon): the same streaming engine as cosmos_stream.engine, with the transformer in MLX.

The 3.4 B-parameter transformer is where the time goes, so that is what runs in MLX, loaded straight from the
Cosmos3-Edge safetensors (no conversion step). The 23 MB TAEHV autoencoder stays in PyTorch (MPS on a Mac).

Checked against the PyTorch engine with the same weights by tests/test_mlx_parity.py (MLX also runs on Linux, so
the check does not need a Mac).
"""
from __future__ import annotations

import glob
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .engine import DURATION_TEMPLATE, RESOLUTION_TEMPLATE, StreamConfig, Timings, _History, flow_sigmas

DTYPES = {"fp16": mx.float16, "fp32": mx.float32, "bf16": mx.bfloat16, None: None}


class CosmosStreamMLX:
    def __init__(self, model_dir: str, taehv_dir: str, config: StreamConfig | None = None, dtype: str | None = None,
                 tae_device: str | None = None, compile: bool = True, lora: str | None = None, low_mem: bool = False,
                 quant: str | None = None):
        import torch
        from transformers import AutoTokenizer

        self.cfg = config or StreamConfig()
        self.dtype = DTYPES[dtype] or mx.float16
        self.device = f"mlx:{mx.default_device()}"
        model_dir = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(model_dir / "text_tokenizer")
        c = json.loads((model_dir / "transformer" / "config.json").read_text())
        self.c = c
        self.hd, self.p, self.zc = c["head_dim"], c["latent_patch_size"], c["latent_channel"]
        self.H, self.Hkv, self.n_layers = c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
        self.g = self.H // self.Hkv
        self.eps = c["rms_norm_eps"]
        self.margin = c["unified_3d_mrope_temporal_modality_margin"]
        self.base_fps, self.t_scale = float(c["base_fps"]), c["timestep_scale"]
        self.relu2 = c.get("hidden_act", "silu") == "relu2"
        self.und_k_norm = bool(c.get("use_und_k_norm_for_gen")) and not c.get("qk_norm_for_text", True)
        self.qk_norm_text = bool(c.get("qk_norm_for_text", True))

        # low_mem: keep only the generation tower in memory; the text tower is read from disk for each new prompt and
        # dropped again (Nano: 14 GB resident instead of 30 GB).
        self.low_mem, self._tdir = low_mem, model_dir / "transformer"
        self.w = self._load_weights(self._tdir, "gen" if low_mem else "all")
        self.lora_meta = self._merge_lora(lora) if lora else {}
        # quant: store the generation tower's big matrices in fewer bits (after the adapter is merged). "8", "6", "4":
        # MLX's affine scheme, one scale and offset per 64 weights; "mxfp8", "mxfp4", "nvfp4": its block floating-point
        # schemes. This always saves memory (Edge's tower: 2.8 GB at 16 bits, 1.5 GB at 8, 0.8 GB at 4). Whether it is
        # FASTER on a given Mac has to be measured (mac/bench_mac.py does): the GPU still multiplies in floating point.
        self.q, self.quant = {}, None
        if quant and str(quant) not in ("16", "none", "fp16"):
            self._quantize_gen(str(quant))
        half = self.hd // 2
        self._inv_freq = mx.array((1.0 / (c["rope_theta"] ** (np.arange(0, self.hd, 2, dtype=np.float32) / self.hd))).astype(np.float32))
        axes = list(c.get("rope_axes_dim") or (c.get("rope_scaling") or {}).get("mrope_section") or [24, 20, 20])
        sel = np.zeros(half, dtype=np.int32); sel[1:axes[1] * 3:3] = 1; sel[2:axes[2] * 3:3] = 2
        self._axis_sel = mx.array(sel)
        self._temb_freqs = mx.array(np.exp(-math.log(10000.0) * np.arange(128, dtype=np.float32) / 128.0))

        # The autoencoder (TAEHV) in PyTorch
        self.torch = torch
        if tae_device is None:
            tae_device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tae_device = torch.device(tae_device)
        import importlib.util
        spec = importlib.util.spec_from_file_location("taehv", str(Path(taehv_dir) / "taehv.py"))
        taehv_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(taehv_mod)
        self._taehv_mod = taehv_mod
        self.tae_dtype = torch.float16 if self.tae_device.type in ("cuda", "mps") else torch.float32
        self.tae = taehv_mod.TAEHV(str(Path(taehv_dir) / "taew2_2.pth")).to(self.tae_device, self.tae_dtype).eval()

        self._compile, self._ids = compile, None
        self._text = None; self._text_neg = None
        self.reset()

    # ------------------------------------------------------------------ weights
    @staticmethod
    def _is_text_key(k: str) -> bool:
        return k.startswith("embed_tokens") or any(t in k for t in (
            ".self_attn.to_q.", ".self_attn.to_k.", ".self_attn.to_v.", ".self_attn.to_out.", ".self_attn.norm_q.", ".self_attn.norm_k.",
            ".self_attn.k_norm_und_for_gen.", ".mlp.", ".input_layernorm.", ".post_attention_layernorm."))

    def _load_weights(self, tdir: Path, which: str = "all") -> dict:
        skip = ("lm_head.", "action_", "audio_", "norm.weight")        # not used for video generation
        w = {}
        for f in sorted(glob.glob(str(tdir / "*.safetensors"))):
            for k, v in mx.load(f).items():
                if k.startswith(skip) or (which != "all" and self._is_text_key(k) != (which == "text")):
                    continue
                keep32 = k.startswith("time_embedder.") or k.endswith("layernorm.weight") or "norm" in k.split(".")[-2]
                w[k] = v.astype(mx.float32 if keep32 else self.dtype)
        mx.eval(w)
        return w

    GEN_MATRICES = (".self_attn.add_q_proj.weight", ".self_attn.add_k_proj.weight", ".self_attn.add_v_proj.weight",
                    ".self_attn.to_add_out.weight", ".mlp_moe_gen.up_proj.weight", ".mlp_moe_gen.down_proj.weight",
                    ".mlp_moe_gen.gate_proj.weight")

    def _quantize_gen(self, quant: str):
        mode, bits, group = ("affine", int(quant), 64) if quant.isdigit() else (quant, None, None)
        self.quant = {"mode": mode, "bits": bits, "group_size": group}
        before = after = 0
        for name in [k for k in self.w if k.endswith(self.GEN_MATRICES)]:
            w = self.w.pop(name); before += w.nbytes
            parts = mx.quantize(w, group_size=group, bits=bits, mode=mode)
            mx.eval(*parts); self.q[name] = parts; after += sum(p.nbytes for p in parts)
        self.quant["gb_before"], self.quant["gb_after"] = round(before / 2**30, 2), round(after / 2**30, 2)

    def _mm(self, x: mx.array, name: str) -> mx.array:
        """x @ W.T for a generation-tower matrix, from the quantized copy if there is one."""
        q = self.q.get(name)
        if q is None:
            return x @ self.w[name].T
        return mx.quantized_matmul(x, q[0], scales=q[1], biases=q[2] if len(q) > 2 else None, transpose=True,
                                   group_size=self.quant["group_size"], bits=self.quant["bits"], mode=self.quant["mode"])

    def _merge_lora(self, path: str) -> dict:
        """Fold a distilled adapter into the weights: W += B @ A (float32), as cosmos_stream.lora.merge_lora does."""
        sd, md = mx.load(path, return_metadata=True)
        for key in [k for k in sd if k.endswith(".lora_A")]:
            name = key[: -len(".lora_A")] + ".weight"
            delta = sd[key[: -len(".lora_A")] + ".lora_B"].astype(mx.float32) @ sd[key].astype(mx.float32)
            self.w[name] = (self.w[name].astype(mx.float32) + delta).astype(self.w[name].dtype)
        mx.eval(self.w)
        return json.loads(md.get("electric_sheep", "{}"))

    @property
    def layer_ids(self) -> list[int]:
        return list(self.cfg.layers) if self.cfg.layers else list(range(self.n_layers))

    def _text_ctx(self, text):
        return [text[0][i] for i in self.layer_ids], [text[1][i] for i in self.layer_ids]

    # ------------------------------------------------------------------ stream state
    def reset(self):
        self.hist = _History()
        self.n_latents = 0
        self.stae = self._taehv_mod.StreamingTAEHV(self.tae)
        self.rng = np.random.default_rng(self.cfg.seed)
        self._fixed_noise = None
        self._prev_out = None; self._prev_cam = None; self._last_cam = None; self._pending = None

    @property
    def grid(self):
        return self.cfg.height // 16 // self.p, self.cfg.width // 16 // self.p

    @property
    def tokens_per_frame(self):
        return self.grid[0] * self.grid[1]

    # ------------------------------------------------------------------ building blocks
    def _rms(self, x: mx.array, weight: mx.array) -> mx.array:
        """Cosmos3NemotronRMSNorm: computed in float32, returned in the working dtype."""
        x32 = x.astype(mx.float32)
        return (x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + self.eps) * weight).astype(self.dtype)

    def _mlp(self, x: mx.array, pre: str) -> mx.array:
        up = self._mm(x, pre + ".up_proj.weight")
        if self.relu2:
            return self._mm(mx.square(mx.maximum(up, 0)), pre + ".down_proj.weight")
        gate = self._mm(x, pre + ".gate_proj.weight")
        return self._mm(gate * mx.sigmoid(gate) * up, pre + ".down_proj.weight")

    def _rope(self, pos: mx.array):
        """pos [3, N] float32 -> cos, sin [N, 1, hd] in the working dtype (see engine.CosmosStream._rope)."""
        freqs = pos[..., None] * self._inv_freq                       # [3, N, hd/2]
        f = mx.where(self._axis_sel == 1, freqs[1], mx.where(self._axis_sel == 2, freqs[2], freqs[0]))
        emb = mx.concatenate([f, f], axis=-1)
        return mx.cos(emb).astype(self.dtype)[:, None, :], mx.sin(emb).astype(self.dtype)[:, None, :]

    @staticmethod
    def _rot(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        half = x.shape[-1] // 2
        return x * cos + mx.concatenate([-x[..., half:], x[..., :half]], axis=-1) * sin

    def _attend(self, q: mx.array, k: mx.array, v: mx.array, mask=None) -> mx.array:
        """q [N, H, hd]; k, v [Hkv, M, hd] -> [N, H*hd]. Grouped-query attention without repeating keys:
        the g query heads that share a key/value head are folded into the sequence axis."""
        N = q.shape[0]
        qg = q.transpose(1, 0, 2).reshape(self.Hkv, self.g * N, self.hd)          # [Hkv, g*N, hd]
        if mask is not None:
            mask = mx.concatenate([mask] * self.g, axis=0)
        o = mx.fast.scaled_dot_product_attention(qg[None], k[None], v[None], scale=1.0 / math.sqrt(self.hd), mask=mask)[0]
        return o.reshape(self.H, N, self.hd).transpose(1, 0, 2).reshape(N, self.H * self.hd)

    # ------------------------------------------------------------------ prompt
    def _tokenize(self, text: str) -> list[int]:
        cfg = self.cfg
        if cfg.add_templates and not text.lstrip().startswith("{"):
            text = text.rstrip(".")
            text = f"{text}. " if text else ""
            text += DURATION_TEMPLATE.format(duration=cfg.template_seconds, fps=cfg.fps) + " "
            text += RESOLUTION_TEMPLATE.format(height=cfg.height, width=cfg.width)
        enc = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                           return_dict=True)
        return list(enc["input_ids"]) + [self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|vision_start|>")]

    def _run_text_tower(self, ids: list[int]):
        w, hd = self.w, self.hd
        und = w["embed_tokens.weight"][mx.array(ids)]
        L = und.shape[0]
        pos = mx.broadcast_to(mx.arange(L, dtype=mx.float32)[None], (3, L))
        cos, sin = self._rope(pos)
        mask = mx.triu(mx.full((L, L), -1e9 if self.dtype == mx.float32 else -6e4, dtype=self.dtype), k=1)
        ks, vs = [], []
        for i in range(self.n_layers):
            a = f"layers.{i}.self_attn."
            x = self._rms(und, w[f"layers.{i}.input_layernorm.weight"])
            q = (x @ w[a + "to_q.weight"].T).reshape(L, self.H, hd)
            k = (x @ w[a + "to_k.weight"].T).reshape(L, self.Hkv, hd)
            v = (x @ w[a + "to_v.weight"].T).reshape(L, self.Hkv, hd).transpose(1, 0, 2)
            if self.qk_norm_text:
                q, k = self._rms(q, w[a + "norm_q.weight"]), self._rms(k, w[a + "norm_k.weight"])
            k_gen = self._rms(k, w[a + "k_norm_und_for_gen.weight"]) if self.und_k_norm else k
            q, k, k_gen = self._rot(q, cos, sin), self._rot(k, cos, sin).transpose(1, 0, 2), self._rot(k_gen, cos, sin).transpose(1, 0, 2)
            und = und + self._attend(q, k, v, mask) @ w[a + "to_out.weight"].T
            und = und + self._mlp(self._rms(und, w[f"layers.{i}.post_attention_layernorm.weight"]), f"layers.{i}.mlp")
            mx.eval(und, k_gen, v)
            ks.append(k_gen); vs.append(v)
        return ks, vs, L

    def set_prompt(self, prompt: str, negative_prompt: str = ""):
        self.prompt = prompt
        if self.low_mem:
            text_w = self._load_weights(self._tdir, "text"); self.w.update(text_w)
        self._text = self._run_text_tower(self._tokenize(prompt))
        need_neg = self.cfg.guidance != 1.0 or (self.cfg.key_steps > 0 and self.cfg.key_guidance != 1.0)
        self._text_neg = self._run_text_tower(self._tokenize(negative_prompt)) if need_neg else None
        if self.low_mem:
            for k in text_w:
                del self.w[k]
            del text_w; mx.clear_cache() if hasattr(mx, "clear_cache") else None

    # ------------------------------------------------------------------ generation tower
    def _positions(self, slots: list[int], L: int) -> mx.array:
        gh, gw = self.grid
        t = np.asarray(slots, dtype=np.float32) * (self.base_fps / self.cfg.fps) + (L + self.margin)
        t = np.broadcast_to(t[:, None, None], (len(slots), gh, gw))
        h = np.broadcast_to(np.arange(gh, dtype=np.float32)[None, :, None], (len(slots), gh, gw))
        w = np.broadcast_to(np.arange(gw, dtype=np.float32)[None, None, :], (len(slots), gh, gw))
        return mx.array(np.stack([t.reshape(-1), h.reshape(-1), w.reshape(-1)], 0))

    def _layers_impl(self, h, cos, sin, ctx_k, ctx_v):
        """The generation-tower layers that run. Returns (hidden, [keys before rotation], [values])."""
        w, hd = self.w, self.hd
        N = h.shape[0]
        ks, vs = [], []
        for j, i in enumerate(self._ids):
            a = f"layers.{i}.self_attn."
            g = self._rms(h, w[f"layers.{i}.input_layernorm_moe_gen.weight"])
            k = self._rms(self._mm(g, a + "add_k_proj.weight").reshape(N, self.Hkv, hd), w[a + "norm_added_k.weight"])
            v = self._mm(g, a + "add_v_proj.weight").reshape(N, self.Hkv, hd).transpose(1, 0, 2)
            ks.append(k.transpose(1, 0, 2)); vs.append(v)
            q = self._rot(self._rms(self._mm(g, a + "add_q_proj.weight").reshape(N, self.H, hd), w[a + "norm_added_q.weight"]), cos, sin)
            kr = self._rot(k, cos, sin).transpose(1, 0, 2)
            if ctx_k is not None:
                kr, v = mx.concatenate([ctx_k[j], kr], axis=1), mx.concatenate([ctx_v[j], v], axis=1)
            h = h + self._mm(self._attend(q, kr, v), a + "to_add_out.weight")
            h = h + self._mlp(self._rms(h, w[f"layers.{i}.post_attention_layernorm_moe_gen.weight"]), f"layers.{i}.mlp_moe_gen")
        return h, ks, vs

    def _gen_forward(self, x, n_clean: int, sigma: float, pos, ctx_k, ctx_v, want_kv: bool = False, want_out: bool = True):
        w = self.w
        h = x.astype(self.dtype) @ w["proj_in.weight"].T + w["proj_in.bias"]
        if n_clean < h.shape[0]:
            t = mx.array([sigma * 1000.0 * self.t_scale], dtype=mx.float32)[:, None] * self._temb_freqs[None]
            e = mx.concatenate([mx.cos(t), mx.sin(t)], axis=-1)
            e = e @ w["time_embedder.linear_1.weight"].T + w["time_embedder.linear_1.bias"]
            e = (e * mx.sigmoid(e)) @ w["time_embedder.linear_2.weight"].T + w["time_embedder.linear_2.bias"]
            e = e.astype(self.dtype)
            h = mx.concatenate([h[:n_clean], h[n_clean:] + e], axis=0) if n_clean else h + e
        cos, sin = self._rope(pos)
        ids = tuple(self.layer_ids)
        if ids != getattr(self, "_ids", None):      # the layer set is baked into the compiled graph
            self._ids = ids
            self._layers = mx.compile(self._layers_impl) if self._compile else self._layers_impl
        h, ks, vs = self._layers(h, cos, sin, ctx_k, ctx_v)
        out = None
        if want_out:
            out = (self._rms(h[n_clean:], w["norm_moe_gen.weight"]) @ w["proj_out.weight"].T + w["proj_out.bias"]).astype(mx.float32)
            mx.eval(out)
        kv = None
        if want_kv:
            kv = list(zip(ks, vs)); mx.eval(ks, vs)
        return out, kv

    def _context(self, text, slots_hist):
        (ks, vs), L = self._text_ctx(text), text[2]
        if not self.hist.k:
            return ks, vs
        cos, sin = self._rope(self._positions(slots_hist, L))
        cos, sin = cos.transpose(1, 0, 2), sin.transpose(1, 0, 2)
        out_k, out_v = [], []
        for i in range(len(ks)):
            hk = mx.concatenate([f[i] for f in self.hist.k], axis=1)
            hv = mx.concatenate([f[i] for f in self.hist.v], axis=1)
            out_k.append(mx.concatenate([ks[i], self._rot(hk, cos, sin)], axis=1)); out_v.append(mx.concatenate([vs[i], hv], axis=1))
        mx.eval(out_k, out_v)
        return out_k, out_v

    def _slots(self):
        if self.cfg.reindex:
            n = len(self.hist.index)
            return list(range(n)), n
        return list(self.hist.index), self.n_latents

    def _push_history(self, kv, tokens):
        cfg, hst, T = self.cfg, self.hist, self.tokens_per_frame
        for f in range(tokens.shape[0] // T):
            sl = slice(f * T, (f + 1) * T)
            if cfg.cache == "exact":
                hst.latents.append(tokens[sl])
            else:
                hst.k.append([k[:, sl] for k, _ in kv]); hst.v.append([v[:, sl] for _, v in kv])
            hst.index.append(self.n_latents); self.n_latents += 1
        while len(hst.index) > cfg.sink + cfg.window:
            j = cfg.sink
            for lst in (hst.k, hst.v, hst.latents, hst.index):
                if len(lst) > j:
                    lst.pop(j)

    # ------------------------------------------------------------------ latents and autoencoder
    def _patchify(self, z: np.ndarray) -> mx.array:
        p, (gh, gw) = self.p, self.grid
        T = z.shape[1]
        return mx.array(np.ascontiguousarray(z.reshape(self.zc, T, gh, p, gw, p).transpose(1, 2, 4, 3, 5, 0)).reshape(T * gh * gw, p * p * self.zc))

    def _unpatchify(self, t: mx.array) -> np.ndarray:
        p, (gh, gw) = self.p, self.grid
        a = np.array(t.astype(mx.float32))
        T = a.shape[0] // (gh * gw)
        return np.ascontiguousarray(a.reshape(T, gh, gw, p, p, self.zc).transpose(5, 0, 1, 3, 2, 4)).reshape(self.zc, T, gh * p, gw * p)

    def encode_frames(self, frames):
        torch = self.torch
        with torch.no_grad():
            zs = []
            z = self.stae.encode(frames.to(self.tae_device, self.tae_dtype).unsqueeze(0))
            while z is not None:
                zs.append(z[0, 0].float().cpu().numpy()); z = self.stae.encode()
        return np.stack(zs, 1) if zs else None

    def decode_latent(self, z: np.ndarray):
        torch = self.torch
        with torch.no_grad():
            frames = []
            f = self.stae.decode(torch.from_numpy(np.ascontiguousarray(z.transpose(1, 0, 2, 3))).unsqueeze(0).to(self.tae_device, self.tae_dtype))
            while f is not None:
                frames.append(f[0, 0]); f = self.stae.decode()
        return torch.stack(frames).float().cpu() if frames else torch.empty(0, 3, self.cfg.height, self.cfg.width)

    def _noise(self, shape) -> np.ndarray:
        if self.cfg.noise == "fixed":
            if self._fixed_noise is None or self._fixed_noise.shape != tuple(shape):
                self._fixed_noise = self.rng.standard_normal(shape, dtype=np.float32)
            return self._fixed_noise
        return self.rng.standard_normal(shape, dtype=np.float32)

    def warmup(self, groups: int | None = None):
        """Run a throwaway stream on noise so every graph shape is compiled before the camera starts."""
        cfg, torch = self.cfg, self.torch
        self.reset(); g = torch.Generator().manual_seed(1)
        for i in range(groups or (cfg.sink + cfg.window + 3)):
            self.step(torch.rand(1 if i == 0 else 4 * cfg.chunk, 3, cfg.height, cfg.width, generator=g))
        self.reset()

    def _sync(self):
        pass      # every forward ends in mx.eval, so the timings already include the GPU work

    # ------------------------------------------------------------------ one group of latent frames
    def denoise_latent(self, z_in: np.ndarray | None, tm: Timings | None = None, n_new: int | None = None, eps: np.ndarray | None = None) -> np.ndarray:
        cfg = self.cfg
        assert self._text is not None, "call set_prompt() first"
        tm = tm or Timings()
        n_new = z_in.shape[1] if z_in is not None else (n_new or cfg.chunk)
        guidance = cfg.guidance
        if self.n_latents == 0 and cfg.key_steps > 0:
            sig = flow_sigmas(cfg.key_steps, cfg.key_strength if z_in is not None else 1.0, cfg.key_shift or cfg.shift)
            guidance = cfg.key_guidance
        else:
            sig = list(cfg.sigmas) if cfg.sigmas else flow_sigmas(cfg.steps, cfg.strength if z_in is not None else 1.0, cfg.shift)
            if cfg.motion_noise > 0 and z_in is not None and self._prev_cam is not None and not cfg.sigmas:
                d = min(1.0, float(np.sqrt(np.mean((z_in[:, :1] - self._prev_cam) ** 2))) / 0.5)
                sig = flow_sigmas(cfg.steps, max(0.05, cfg.strength - cfg.motion_noise * d), cfg.shift)
        use_neg = self._text_neg is not None and guidance != 1.0
        shape = (self.zc, n_new, cfg.height // 16, cfg.width // 16)
        eps = self._noise(shape) if eps is None else eps
        if z_in is None:
            x = eps.copy()
        else:
            z_cam = z_in
            if cfg.feedback > 0 and self._prev_out is not None:
                carried = self._prev_out[:, -1:]
                if cfg.feedback_mode == "delta":
                    carried = carried + (z_cam - self._prev_cam)
                z_in = (1 - cfg.feedback) * z_cam + cfg.feedback * carried
            self._prev_cam = z_cam[:, -1:]
            x = (1 - sig[0]) * z_in + sig[0] * eps
        x = self._patchify(x.astype(np.float32))
        L = self._text[2]
        slots_hist, slot_new = self._slots()
        slots_new = list(range(slot_new, slot_new + n_new))
        t0 = time.perf_counter()

        if cfg.cache == "exact":
            ctx = self._text_ctx(self._text); ctx_neg = self._text_ctx(self._text_neg) if use_neg else None
            clean = mx.concatenate(self.hist.latents, axis=0) if self.hist.latents else None
            pos = self._positions(slots_hist + slots_new, L)
            pos_neg = self._positions(slots_hist + slots_new, self._text_neg[2]) if use_neg else None
        else:
            ctx = self._context(self._text, slots_hist)
            ctx_neg = self._context(self._text_neg, slots_hist) if use_neg else None
            clean = None
            pos = self._positions(slots_new, L)
            pos_neg = self._positions(slots_new, self._text_neg[2]) if use_neg else None
        n_clean = clean.shape[0] if clean is not None else 0

        kv = None
        for i, s in enumerate(sig):
            s_next = sig[i + 1] if i + 1 < len(sig) else 0.0
            want_kv = (cfg.cache == "last_step") and i == len(sig) - 1
            xin = mx.concatenate([clean, x], axis=0) if n_clean else x
            v, kv_i = self._gen_forward(xin, n_clean, s, pos, ctx[0], ctx[1], want_kv)
            tm.passes += 1
            if ctx_neg is not None:
                v_neg, _ = self._gen_forward(xin, n_clean, s, pos_neg, ctx_neg[0], ctx_neg[1])
                v = v_neg + guidance * (v - v_neg); tm.passes += 1
            if want_kv:
                kv = [(k[:, n_clean:], vv[:, n_clean:]) for k, vv in kv_i]
            if cfg.sampler == "renoise" and s_next > 0:
                x0 = x - s * v
                x = (1 - s_next) * x0 + s_next * self._patchify(self.rng.standard_normal(shape, dtype=np.float32))
            else:
                x = x + (s_next - s) * v
            mx.eval(x)
        t1 = time.perf_counter(); tm.denoise += t1 - t0

        if cfg.cache == "replay":
            _, kv = self._gen_forward(x, x.shape[0], 0.0, pos, ctx[0], ctx[1], want_kv=True, want_out=False)
            tm.passes += 1; tm.replay += time.perf_counter() - t1
        self._push_history(kv, x)
        z = self._unpatchify(x)
        self._prev_out = z
        return z

    def step(self, frames):
        """Same contract as engine.CosmosStream.step: frames [T, 3, H, W] torch tensor in [0, 1] -> (frames or None, Timings)."""
        torch = self.torch
        tm = Timings(); t0 = time.perf_counter()
        z_in = None
        if frames is not None:
            if self.stae.n_frames_encoded == 0 and frames.shape[0] % 4:
                pad = 4 - frames.shape[0] % 4
                frames = torch.cat([frames[:1].expand(pad, -1, -1, -1), frames], 0)
            z = self.encode_frames(frames)
            if z is not None:
                self._pending = z if self._pending is None else np.concatenate([self._pending, z], 1)
            tm.encode = time.perf_counter() - t0
            need = 1 if self.n_latents == 0 else self.cfg.chunk
            if self._pending is None or self._pending.shape[1] < need:
                return None, tm
            z_in, self._pending = self._pending[:, :need], (self._pending[:, need:] if self._pending.shape[1] > need else None)
        if (self.cfg.skip_static > 0 and z_in is not None and self._prev_out is not None and self._last_cam is not None
                and z_in.shape == self._last_cam.shape and float(np.sqrt(np.mean((z_in - self._last_cam) ** 2))) < self.cfg.skip_static):
            z = self._prev_out; tm.skipped = True
        else:
            if z_in is not None:
                self._last_cam = z_in
            z = self.denoise_latent(z_in, tm)
        t2 = time.perf_counter()
        out = self.decode_latent(z)
        t3 = time.perf_counter()
        tm.decode = t3 - t2; tm.total = t3 - t0
        return out, tm
