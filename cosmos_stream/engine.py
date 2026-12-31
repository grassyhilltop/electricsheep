"""CosmosStream: Cosmos3-Edge as a streaming video-to-video model.

The stock pipeline denoises a whole clip at once: every step runs both transformer towers over the text and
every frame, twice (classifier-free guidance), for 20 steps. This engine restructures the same weights for a
live stream, one latent frame (4 video frames) at a time:

  1. Text-tower cache.  Cosmos 3 is a mixture of two transformers. The text ("understanding") tower is causal and
     never attends to video tokens, so its per-layer keys and values depend only on the prompt. They are computed
     once per prompt and reused for every step of every frame.  [StreamDiffusion: prompt cache]
  2. Rolling KV cache.  Finished latent frames are kept as attention keys/values (not re-run), a few recent
     ones plus pinned "sink" frames from the start of the stream.  [StreamDiffusionV2 / causal Cosmos 3]
  3. Img2img from the camera.  Each new latent starts from the encoded camera frames plus noise at `strength`,
     not from pure noise, so 1-4 steps suffice.  [SDEdit, StreamDiffusion]
  4. No classifier-free guidance by default (one pass per step instead of two).  [StreamDiffusion]
  5. Tiny streaming autoencoder (TAEHV, taew2_2) instead of the 1.4 GB Wan 2.2 VAE.

Only the generation tower runs per step, on the tokens of the one new latent frame.

The module is plain PyTorch and runs on CUDA, Apple MPS and CPU. `cosmos_stream.mlx_engine` mirrors it in MLX.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."


@dataclass
class StreamConfig:
    width: int = 448
    height: int = 256
    fps: float = 24.0                 # frame rate the model is told the video has
    steps: int = 2                    # denoising steps per latent frame
    strength: float = 0.7             # starting noise level in (0, 1]; 1.0 ignores the camera latent
    shift: float = 3.0                # flow time shift: sigma = shift*u / (1 + (shift-1)*u)
    sigmas: list[float] | None = None  # explicit noise levels (overrides steps/strength/shift), e.g. [0.7, 0.4]
    sampler: str = "euler"            # "euler" (deterministic) or "renoise" (predict x0, re-noise; for distilled weights)
    window: int = 4                   # recent finished latent frames kept as context
    sink: int = 1                     # first frames of the stream pinned as context
    cache: str = "replay"             # "replay": one extra clean pass fills the KV cache; "last_step": reuse the
                                      # final denoising step's keys/values (free); "exact": no cache, re-run context
    reindex: bool = True              # keep context positions compact as the window slides
    guidance: float = 1.0             # classifier-free guidance scale; 1.0 = off (one pass per step)
    rcfg: float = 1.0                 # residual guidance against the camera latent itself (StreamDiffusion's
                                      # "self-negative" R-CFG); > 1 pushes away from the input, costs no extra pass
    chunk: int = 1                    # latent frames denoised together per call (latency = 4*chunk frames)
    key_steps: int = 0                # > 0: the stream's first latent (the pinned style keyframe every later frame
    key_strength: float = 0.6         #      attends to) is made with its own, slower settings
    key_guidance: float = 1.0
    key_shift: float | None = None
    noise: str = "fresh"              # "fresh" noise per latent frame, or "fixed" (same noise every frame)
    feedback: float = 0.0             # how much each frame starts from the previous output instead of the camera
    feedback_mode: str = "delta"      # "delta": previous output + the camera latent's change since then (carries the
                                      # style forward, injects only motion); "blend": plain mix with the previous output
    layers: list[int] | None = None   # generation-tower layers to run (None = all 28); a pruned student names fewer
    motion_noise: float = 0.0         # StreamDiffusionV2's motion-aware noise: lower the noise level by up to this
                                      # much when the camera latent changes a lot (fast motion keeps its structure)
    skip_static: float = 0.0          # > 0: when the camera latent changed less than this (RMS), repeat the last
                                      # output instead of running the model (StreamDiffusion's similarity filter)
    seed: int = 0
    add_templates: bool = True        # append the duration/resolution sentences the model was trained with
    template_seconds: float = 5.0     # duration reported in the template


@dataclass
class Timings:
    encode: float = 0.0
    denoise: float = 0.0
    replay: float = 0.0
    decode: float = 0.0
    total: float = 0.0
    passes: int = 0
    skipped: bool = False

    def as_ms(self) -> dict:
        return {k: round(getattr(self, k) * 1000, 2) for k in ("encode", "denoise", "replay", "decode", "total")} | {
            "passes": self.passes}


@dataclass
class _History:
    """Per-layer keys (before rotation) and values of finished latent frames."""
    k: list[list[torch.Tensor]] = field(default_factory=list)   # [frame][layer] -> [Hkv, T, hd]
    v: list[list[torch.Tensor]] = field(default_factory=list)
    latents: list[torch.Tensor] = field(default_factory=list)   # [frame] -> [T, patch_dim] clean tokens (exact mode)
    index: list[int] = field(default_factory=list)              # absolute latent index of each kept frame


def flow_sigmas(steps: int, strength: float, shift: float) -> list[float]:
    """Noise levels for `steps` Euler steps from `strength` down to 0, with the usual flow time shift."""
    strength = min(max(strength, 1e-3), 1.0)
    # invert sigma = shift*u/(1+(shift-1)*u) at sigma = strength, then space u evenly
    u0 = strength / (shift - (shift - 1.0) * strength)
    us = [u0 * (1 - i / steps) for i in range(steps)]
    return [shift * u / (1 + (shift - 1) * u) for u in us]


class CosmosStream:
    def __init__(self, model_dir: str, taehv_dir: str, config: StreamConfig | None = None, device: str | None = None,
                 dtype: torch.dtype | None = None, full_vae: bool = False, lora: str | None = None, low_vram: bool = False,
                 low_ram: bool = False):
        from diffusers import Cosmos3OmniTransformer
        from transformers import AutoTokenizer

        self.cfg = config or StreamConfig()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        if dtype is None:   # half precision on GPUs (bf16 is what NVIDIA tested; fp16 checks out within 0.3%)
            dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(self.device.type, torch.float32)
            if self.device.type == "cuda":      # GPUs before Ampere (T4) have no native bfloat16
                try:
                    native = torch.cuda.is_bf16_supported(including_emulation=False)
                except TypeError:
                    native = torch.cuda.get_device_capability()[0] >= 8
                dtype = torch.bfloat16 if native else torch.float16
        self.dtype = dtype
        model_dir = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(model_dir / "text_tokenizer")
        # Cosmos 3 is a mixture of two transformers and only one works at a time: the text tower once per prompt, the
        # generation tower for every frame. With low_vram the tower not in use waits in CPU memory, so the GPU holds
        # one tower instead of two (Edge: 3.5 GB instead of 6.7 GB; Nano: 14 GB instead of 30 GB).
        # low_ram is for machines whose CPU memory cannot hold the checkpoint (Nano is 30 GB; a Colab T4 has 12.9 GB):
        # the model is built without weights and each tensor goes from the file straight to the device. The generation
        # tower stays there; the text tower is never resident, its layers pass through one at a time per prompt.
        self.low_ram = bool(low_ram)
        self.low_vram = low_vram and self.device.type != "cpu" and not self.low_ram
        self._gen_changed = bool(lora)              # weights that differ from the files cannot be read back from them
        if self.low_ram:
            self.tr = self._load_streamed(model_dir / "transformer")
        else:
            self.tr = Cosmos3OmniTransformer.from_pretrained(model_dir / "transformer", torch_dtype=dtype).eval()
            if not self.low_vram:
                self.tr = self.tr.to(self.device)
            self.tr.lm_head = None                  # the text head is never used for video; frees 0.5 GB
        self.lora_meta = {}
        if lora:                                    # a distilled student: fold the adapter into the weights
            from .lora import merge_lora
            self.lora_meta = merge_lora(self.tr, lora)
        c = self.tr.config
        self.hd, self.p, self.zc = c.head_dim, c.latent_patch_size, c.latent_channel
        self.margin, self.base_fps, self.t_scale = c.unified_3d_mrope_temporal_modality_margin, float(c.base_fps), c.timestep_scale
        self._temb_dtype = next(self.tr.time_embedder.parameters()).dtype
        half = c.head_dim // 2
        self._inv_freq = (1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32) / c.head_dim))).to(self.device)
        axes = list(c.rope_axes_dim)
        sel = torch.zeros(half, dtype=torch.long)
        sel[1:axes[1] * 3:3] = 1
        sel[2:axes[2] * 3:3] = 2
        self._axis_sel = sel.to(self.device)
        self.gqa_native = self.device.type == "cuda"
        self.kv_groups = c.num_attention_heads // c.num_key_value_heads

        vcfg = json.loads((model_dir / "vae" / "config.json").read_text())
        self.lat_mean = torch.tensor(vcfg["latents_mean"], device=self.device, dtype=torch.float32).view(1, 1, -1, 1, 1)
        self.lat_std = torch.tensor(vcfg["latents_std"], device=self.device, dtype=torch.float32).view(1, 1, -1, 1, 1)

        import importlib.util
        spec = importlib.util.spec_from_file_location("taehv", str(Path(taehv_dir) / "taehv.py"))
        taehv_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(taehv_mod)
        self._taehv_mod = taehv_mod
        tae_dtype = torch.float16 if self.device.type in ("cuda", "mps") else torch.float32
        self.tae = taehv_mod.TAEHV(str(Path(taehv_dir) / "taew2_2.pth")).to(self.device, tae_dtype).eval()
        self.tae_dtype = tae_dtype
        self.vae = None
        if full_vae:
            from diffusers import AutoencoderKLWan
            self.vae = AutoencoderKLWan.from_pretrained(model_dir / "vae", torch_dtype=torch.float32).to(self.device).eval()

        if self.low_vram:
            self._place("gen", self.device)
        self._compiled = None
        self._text = None       # (K list, V list, L) for the prompt
        self._text_neg = None
        self.reset()

    # ------------------------------------------------------------------ stream state
    def reset(self):
        self.hist = _History()
        self.n_latents = 0
        self.stae = self._taehv_mod.StreamingTAEHV(self.tae)
        self.gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self._fixed_noise = None
        self._prev_out = None
        self._prev_cam = None
        self._last_cam = None
        self._pending = None

    @property
    def grid(self) -> tuple[int, int]:
        """Patch grid (rows, cols) of one latent frame."""
        return self.cfg.height // 16 // self.p, self.cfg.width // 16 // self.p

    @property
    def tokens_per_frame(self) -> int:
        return self.grid[0] * self.grid[1]

    # ------------------------------------------------------------------ prompt
    def _tokenize(self, text: str) -> torch.Tensor:
        cfg = self.cfg
        if cfg.add_templates and not text.lstrip().startswith("{"):
            text = text.rstrip(".")
            text = f"{text}. " if text else ""
            text += DURATION_TEMPLATE.format(duration=cfg.template_seconds, fps=cfg.fps) + " "
            text += RESOLUTION_TEMPLATE.format(height=cfg.height, width=cfg.width)
        enc = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                           return_dict=True)
        ids = list(enc["input_ids"]) + [self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|vision_start|>")]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def _rope(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pos: [3, N] float (time, row, col) positions -> cos, sin of shape [N, 1, head_dim].

        Interleaved multi-axis rotary embedding, as in Cosmos3VLTextRotaryEmbedding: every frequency slot uses the
        time position, except slots 1, 4, 7, ... (row) and 2, 5, 8, ... (column) within the first 3*axes_dim slots.
        Computed in float32: bfloat16 cannot tell neighbouring positions apart beyond 256.
        """
        freqs = pos.float().unsqueeze(-1) * self._inv_freq            # [3, N, hd/2]
        f = torch.where(self._axis_sel == 1, freqs[1], torch.where(self._axis_sel == 2, freqs[2], freqs[0]))
        emb = torch.cat((f, f), dim=-1)                               # [N, hd]
        return emb.cos().to(self.dtype).unsqueeze(1), emb.sin().to(self.dtype).unsqueeze(1)

    @staticmethod
    def _rot(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """q: [H, N, hd]; k, v: [Hkv, M, hd] -> [N, H*hd]. Grouped-query attention."""
        if self.gqa_native:
            o = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal, enable_gqa=True)[0]
        else:
            g = self.kv_groups
            o = F.scaled_dot_product_attention(q[None], k.repeat_interleave(g, 0)[None], v.repeat_interleave(g, 0)[None],
                                               is_causal=causal)[0]
        return o.transpose(0, 1).flatten(-2)

    @torch.no_grad()
    def _run_text_tower(self, ids: torch.Tensor):
        tr, hd = self.tr, self.hd
        und = self._embed_streamed(ids) if self.low_ram else tr.embed_tokens(ids)
        L = und.shape[0]
        pos = torch.arange(L, dtype=torch.float32, device=self.device).unsqueeze(0).expand(3, -1)
        cos, sin = self._rope(pos)
        ks, vs = [], []
        for i, layer in enumerate(tr.layers):
            if self.low_ram:                    # this layer's text weights: on the device for this iteration only
                self._stream(self._names["text_layers"][i])
            a = layer.self_attn
            x = layer.input_layernorm(und)
            q = a.norm_q(a.to_q(x).unflatten(-1, (-1, hd)))
            k = a.norm_k(a.to_k(x).unflatten(-1, (-1, hd)))
            v = a.to_v(x).unflatten(-1, (-1, hd))
            k_gen = a.k_norm_und_for_gen(k) if a.k_norm_und_for_gen is not None else k
            q, k, k_gen = self._rot(q, cos, sin), self._rot(k, cos, sin), self._rot(k_gen, cos, sin)
            und = und + a.to_out(self._attend(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), causal=True))
            und = und + layer.mlp(layer.post_attention_layernorm(und))
            ks.append(k_gen.transpose(0, 1).contiguous()); vs.append(v.transpose(0, 1).contiguous())
            if self.low_ram:
                self._drop(self._names["text_layers"][i])
        return ks, vs, L

    # ------------------------------------------------------------------ low_ram: weights from the files to the device
    def _load_streamed(self, tdir: Path):
        """The transformer built from its config alone (parameters are placeholders on the "meta" device), then the
        generation tower and the few small shared tensors read from the safetensors files straight to the device.
        The text tower and its token table stay on disk (`_run_text_tower`, `_embed_streamed`)."""
        from accelerate import init_empty_weights
        from diffusers import Cosmos3OmniTransformer
        from safetensors import safe_open
        with init_empty_weights():
            self.tr = tr = Cosmos3OmniTransformer.from_config(Cosmos3OmniTransformer.load_config(tdir)).eval()
        tr.lm_head = None
        self._fp32_modules = list(getattr(tr, "_keep_in_fp32_modules", None) or [])   # what from_pretrained leaves in fp32
        self._shard = {}                        # tensor name -> file
        for f in sorted(Path(tdir).glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as h:
                self._shard.update({k: str(f) for k in h.keys()})
        if not self._shard:
            raise FileNotFoundError(f"low_ram needs safetensors weights; none in {tdir}")
        path = {id(m): n for n, m in tr.named_modules()}
        under = lambda mods: [f"{path[id(m)]}.{k}" for m in mods for k, _ in m.named_parameters()]
        gen, text = under(self._tower("gen")), under(self._tower("text"))
        emb = [n for n in text if not n.startswith("layers.")]
        taken = set(gen) | set(text)
        if len(taken) != len(gen) + len(text):
            raise RuntimeError("a parameter belongs to both towers; low_ram cannot place it")
        rest = [n for n, _ in tr.named_parameters() if n not in taken]      # Nano: the text tower's final norm
        self._names = {"gen": gen, "rest": rest, "embed": emb,
                       "text_layers": [[n for n in text if n.startswith(f"layers.{i}.")] for i in range(len(tr.layers))]}
        self._stream(gen + rest)
        return tr

    def _owner(self, name: str):
        mod, parts = self.tr, name.split(".")
        for p in parts[:-1]:
            mod = getattr(mod, p)
        return mod, parts[-1]

    def _stream(self, names: list[str]):
        """Read these parameters from the files, one tensor at a time (memory-mapped), to the device in the working
        precision. CPU memory holds one tensor at most on its way through."""
        from safetensors import safe_open
        by_file: dict[str, list[str]] = {}
        for n in names:
            if n not in self._shard:
                raise KeyError(f"{n} is not in the checkpoint")
            by_file.setdefault(self._shard[n], []).append(n)
        for f, ns in by_file.items():
            with safe_open(f, framework="pt") as h:
                for n in ns:
                    mod, leaf = self._owner(n)
                    old = mod._parameters[leaf]
                    t = h.get_tensor(n)
                    if tuple(t.shape) != tuple(old.shape):
                        raise RuntimeError(f"{n}: the checkpoint has {tuple(t.shape)}, the model {tuple(old.shape)}")
                    dt = t.dtype
                    if t.is_floating_point():
                        dt = torch.float32 if any(m in n.split(".") for m in self._fp32_modules) else self.dtype
                    t = t.to(dtype=dt).to(self.device)              # the cast on the CPU, as from_pretrained does it
                    mod._parameters[leaf] = torch.nn.Parameter(t, requires_grad=old.requires_grad)
                    del t, old

    def _drop(self, names: list[str]):
        """Free these parameters (placeholders again). They can be streamed back from the files."""
        for n in names:
            mod, leaf = self._owner(n)
            old = mod._parameters[leaf]
            if old.device.type != "meta":
                mod._parameters[leaf] = torch.nn.Parameter(torch.empty(old.shape, dtype=old.dtype, device="meta"),
                                                           requires_grad=old.requires_grad)
        if names and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _embed_streamed(self, ids: torch.Tensor) -> torch.Tensor:
        """embed_tokens(ids) without loading the table (Nano: 152k x 4096): only the rows of the prompt's tokens."""
        from safetensors import safe_open
        name = self._names["embed"][0]
        uniq, inv = torch.unique(ids.cpu(), return_inverse=True)
        with safe_open(self._shard[name], framework="pt") as h:
            table = h.get_slice(name)
            rows = torch.cat([table[i:i + 1] for i in uniq.tolist()], 0)
        return rows.to(dtype=self.dtype).to(self.device)[inv.to(self.device)]

    def resident(self) -> dict:
        """Bytes of transformer parameters that are in memory now, per device type (placeholders count as nothing)."""
        out: dict[str, int] = {}
        for p in self.tr.parameters():
            if p.device.type != "meta":
                out[p.device.type] = out.get(p.device.type, 0) + p.numel() * p.element_size()
        return out

    def _tower(self, which: str):
        """The modules of one tower: "text" (understanding) or "gen" (generation)."""
        tr, mods = self.tr, []
        for layer in tr.layers:
            a = layer.self_attn
            if which == "text":
                mods += [a.to_q, a.to_k, a.to_v, a.to_out, a.norm_q, a.norm_k, layer.mlp, layer.input_layernorm, layer.post_attention_layernorm]
                mods += [a.k_norm_und_for_gen] if a.k_norm_und_for_gen is not None else []
            else:
                mods += [a.add_q_proj, a.add_k_proj, a.add_v_proj, a.to_add_out, a.norm_added_q, a.norm_added_k, layer.mlp_moe_gen,
                         layer.input_layernorm_moe_gen, layer.post_attention_layernorm_moe_gen]
        return mods + ([tr.embed_tokens] if which == "text" else [tr.proj_in, tr.proj_out, tr.time_embedder, tr.norm_moe_gen])

    def _place(self, which: str, device):
        if self.low_ram:        # no copy in CPU memory to park a tower in: here the other place is "meta" = only in the files
            if which != "gen":
                return          # the text tower is never resident (`_run_text_tower` streams it layer by layer)
            if torch.device(device).type != "meta":
                self._stream([n for n in self._names["gen"] if self.tr.get_parameter(n).device.type == "meta"])
            else:
                if self._gen_changed or getattr(self, "quant_applied", ""):
                    raise RuntimeError("the generation tower was changed after loading (LoRA or quantisation) and "
                                       "cannot be read back from the files, so it cannot leave the device")
                self._drop(self._names["gen"])
            return
        for m in self._tower(which):
            m.to(device)

    @torch.no_grad()
    def set_prompt(self, prompt: str, negative_prompt: str = ""):
        """Run the text tower once and cache its keys/values. Call again any time to change the prompt live."""
        self.prompt = prompt
        if self.low_ram:
            return self._set_prompt_low_ram(prompt, negative_prompt)
        swapped = False
        if self.low_vram:
            try:
                self._place("text", self.device)
            except torch.OutOfMemoryError:        # both towers do not fit: the generation tower steps aside
                self._place("text", "cpu"); self._place("gen", "cpu"); torch.cuda.empty_cache()
                self._place("text", self.device); swapped = True
        self._text = self._run_text_tower(self._tokenize(prompt))
        need_neg = self.cfg.guidance != 1.0 or (self.cfg.key_steps > 0 and self.cfg.key_guidance != 1.0)
        self._text_neg = self._run_text_tower(self._tokenize(negative_prompt)) if need_neg else None
        if self.low_vram:
            self._place("text", "cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if swapped:
                self._place("gen", self.device)

    def _set_prompt_low_ram(self, prompt: str, negative_prompt: str):
        """set_prompt when the weights live in the files. The text tower passes through the device one layer at a
        time next to the generation tower (Nano: 0.36 GiB per layer in 16 bit). If even that does not fit, the
        generation tower is freed for the duration and read back from the files afterwards (slow: all of it)."""
        need_neg = self.cfg.guidance != 1.0 or (self.cfg.key_steps > 0 and self.cfg.key_guidance != 1.0)

        def run():
            text = self._run_text_tower(self._tokenize(prompt))
            return text, (self._run_text_tower(self._tokenize(negative_prompt)) if need_neg else None)
        oom = False
        try:
            self._text, self._text_neg = run()
        except torch.OutOfMemoryError:
            oom = True              # handled below: the exception object holds the frames, and with them the tensors
        if oom:
            self._drop([n for ns in self._names["text_layers"] for n in ns])
            self._place("gen", "meta")
            try:
                self._text, self._text_neg = run()
            finally:
                self._drop([n for ns in self._names["text_layers"] for n in ns])
                self._place("gen", self.device)

    # ------------------------------------------------------------------ generation tower
    def _positions(self, slots: list[int], L: int) -> torch.Tensor:
        """mRoPE positions [3, len(slots)*tokens] for latent frames placed at integer time slots."""
        gh, gw = self.grid
        t = torch.tensor(slots, dtype=torch.float32, device=self.device) * (self.base_fps / self.cfg.fps) + (L + self.margin)
        t = t.view(-1, 1, 1).expand(-1, gh, gw)
        h = torch.arange(gh, dtype=torch.float32, device=self.device).view(1, -1, 1).expand(len(slots), -1, gw)
        w = torch.arange(gw, dtype=torch.float32, device=self.device).view(1, 1, -1).expand(len(slots), gh, -1)
        return torch.stack([t.flatten(), h.flatten(), w.flatten()], 0)

    @property
    def layer_ids(self) -> list[int]:
        return list(self.cfg.layers) if self.cfg.layers else list(range(len(self.tr.layers)))

    def _gen_impl(self, x: torch.Tensor, n_clean: int, sigma: float, pos: torch.Tensor,
                  ctx_k: list[torch.Tensor] | None, ctx_v: list[torch.Tensor] | None, want_kv: bool = False,
                  want_out: bool = True):
        """Generation tower over tokens x [N, patch_dim]; the first n_clean tokens are clean context (no timestep).

        ctx_k/ctx_v: cached keys/values, one entry per layer that runs ([Hkv, M, hd], keys already rotated).
        Returns (velocity for the noisy tokens [N - n_clean, patch_dim] or None, per-layer (k unrotated, v) or None).
        Gradients flow (the distillation script trains through this); `_gen_forward` is the no-grad entry point.
        """
        tr, hd = self.tr, self.hd
        h = tr.proj_in(x.to(self.dtype))
        if n_clean < h.shape[0]:
            t = torch.tensor([sigma * 1000.0 * self.t_scale], device=self.device, dtype=torch.float32)
            temb = tr.time_embedder(tr.time_proj(t).to(self._temb_dtype)).to(self.dtype)   # embedder stays fp32
            h = torch.cat([h[:n_clean], h[n_clean:] + temb], 0) if n_clean else h + temb
        cos, sin = self._rope(pos)
        kv = [] if want_kv else None
        ids = self.layer_ids
        for j, i in enumerate(ids):
            layer = tr.layers[i]
            a = layer.self_attn
            g = layer.input_layernorm_moe_gen(h)
            k = a.norm_added_k(a.add_k_proj(g).unflatten(-1, (-1, hd)))
            v = a.add_v_proj(g).unflatten(-1, (-1, hd)).transpose(0, 1)
            if want_kv:
                kv.append((k.transpose(0, 1).contiguous(), v.contiguous()))
                if j == len(ids) - 1 and not want_out:
                    break
            q = self._rot(a.norm_added_q(a.add_q_proj(g).unflatten(-1, (-1, hd))), cos, sin).transpose(0, 1)
            k = self._rot(k, cos, sin).transpose(0, 1)
            if ctx_k is not None:
                k, v = torch.cat([ctx_k[j], k], 1), torch.cat([ctx_v[j], v], 1)
            h = h + a.to_add_out(self._attend(q, k, v))
            h = h + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(h))
        out = tr.proj_out(tr.norm_moe_gen(h[n_clean:])).float() if want_out else None
        return out, kv

    @torch.no_grad()
    def _gen_forward(self, *args, **kwargs):
        if self._compiled is None:
            return self._gen_impl(*args, **kwargs)
        # CUDA-graph outputs are overwritten by the next call: copy what is kept (the cache entries, the velocity).
        out, kv = self._compiled(*args, **kwargs)
        return (out.clone() if out is not None else None), ([(k.clone(), v.clone()) for k, v in kv] if kv is not None else None)

    def compile(self, mode: str = "reduce-overhead"):
        """Compile the generation pass (torch.compile; on CUDA "reduce-overhead" records CUDA graphs).

        At 100 to 400 tokens a pass is bound by Python and dispatch overhead, not arithmetic, so this is where the
        time is. Each new combination of shapes (context length while the window fills, token count) compiles once;
        `warmup()` walks through them before the stream starts."""
        self._compiled = torch.compile(self._gen_impl, mode=mode, fullgraph=False)

    @torch.no_grad()
    def warmup(self, groups: int | None = None):
        """Run a throwaway stream on noise so every shape is compiled and cudnn has picked its algorithms."""
        cfg = self.cfg
        n = groups or (cfg.sink + cfg.window + 3)
        self.reset()
        g = torch.Generator().manual_seed(1)
        for i in range(n):
            self.step(torch.rand(1 if i == 0 else 4 * cfg.chunk, 3, cfg.height, cfg.width, generator=g))
        self.reset()

    def _text_ctx(self, text):
        """The text cache for the layers that run."""
        return [text[0][i] for i in self.layer_ids], [text[1][i] for i in self.layer_ids]

    def _context(self, text, slots_hist: list[int]):
        """Per-layer context keys/values: text cache followed by the rotated history cache."""
        ks, vs = self._text_ctx(text)
        if not self.hist.k:
            return ks, vs
        pos = self._positions(slots_hist, text[2])
        cos, sin = self._rope(pos)                    # [M, 1, hd]
        cos, sin = cos.transpose(0, 1), sin.transpose(0, 1)   # [1, M, hd]
        out_k, out_v = [], []
        for j in range(len(ks)):
            hk = torch.cat([f[j] for f in self.hist.k], 1)
            hv = torch.cat([f[j] for f in self.hist.v], 1)
            out_k.append(torch.cat([ks[j], self._rot(hk, cos, sin)], 1)); out_v.append(torch.cat([vs[j], hv], 1))
        return out_k, out_v

    def _slots(self) -> tuple[list[int], int]:
        """Time slots for the kept history frames and for the new frame."""
        if self.cfg.reindex:
            n = len(self.hist.index)
            return list(range(n)), n
        return list(self.hist.index), self.n_latents

    def _push_history(self, kv, tokens: torch.Tensor):
        """Add the finished latent frames (tokens [n*T, patch_dim], kv per layer over the same tokens) to the context."""
        cfg, hst, T = self.cfg, self.hist, self.tokens_per_frame
        for f in range(tokens.shape[0] // T):
            sl = slice(f * T, (f + 1) * T)
            if cfg.cache == "exact":
                hst.latents.append(tokens[sl])
            else:
                hst.k.append([k[:, sl] for k, _ in kv]); hst.v.append([v[:, sl] for _, v in kv])
            hst.index.append(self.n_latents); self.n_latents += 1
        while len(hst.index) > cfg.sink + cfg.window:
            j = cfg.sink        # evict the oldest frame that is not a sink
            for lst in (hst.k, hst.v, hst.latents, hst.index):
                if len(lst) > j:
                    lst.pop(j)

    # ------------------------------------------------------------------ latent <-> tokens, autoencoder
    def _patchify(self, z: torch.Tensor) -> torch.Tensor:
        """[C, T, h, w] -> [T*gh*gw, p*p*C], tokens ordered (t, row, col)."""
        p, (gh, gw) = self.p, self.grid
        T = z.shape[1]
        return z.reshape(self.zc, T, gh, p, gw, p).permute(1, 2, 4, 3, 5, 0).reshape(T * gh * gw, p * p * self.zc)

    def _unpatchify(self, t: torch.Tensor) -> torch.Tensor:
        """[T*gh*gw, p*p*C] -> [C, T, h, w]"""
        p, (gh, gw) = self.p, self.grid
        T = t.shape[0] // (gh * gw)
        return t.reshape(T, gh, gw, p, p, self.zc).permute(5, 0, 1, 3, 2, 4).reshape(self.zc, T, gh * p, gw * p)

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor | None:
        """frames: [T, 3, H, W] in [0, 1]. Returns latents [C, T/4, h, w] (None until 4 frames have arrived).

        TAEHV (taew2_2) reads and writes the normalized latents the diffusion model works in (bench/tae_check.py)."""
        zs = []
        z = self.stae.encode(frames.to(self.device, self.tae_dtype).unsqueeze(0))
        while z is not None:
            zs.append(z[0, 0].float()); z = self.stae.encode()
        return torch.stack(zs, 1) if zs else None

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        """z: latents [C, T, h, w] -> frames [T', 3, H, W] in [0, 1] (1 frame for the stream's first latent, then 4 each)."""
        frames = []
        f = self.stae.decode(z.permute(1, 0, 2, 3).unsqueeze(0).to(self.tae_dtype))
        while f is not None:
            frames.append(f[0, 0]); f = self.stae.decode()
        return torch.stack(frames).float() if frames else torch.empty(0, 3, self.cfg.height, self.cfg.width)

    # ------------------------------------------------------------------ one latent frame
    def _noise(self, shape) -> torch.Tensor:
        if self.cfg.noise == "fixed":
            if self._fixed_noise is None:
                self._fixed_noise = torch.randn(shape, generator=self.gen).to(self.device)
            return self._fixed_noise
        return torch.randn(shape, generator=self.gen).to(self.device)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @torch.no_grad()
    def denoise_latent(self, z_in: torch.Tensor | None, tm: Timings | None = None, n_new: int | None = None) -> torch.Tensor:
        """Generate the next latent frames. z_in: camera latents [C, n, h, w], or None for pure generation of n_new."""
        cfg = self.cfg
        assert self._text is not None, "call set_prompt() first"
        tm = tm or Timings()
        n_new = z_in.shape[1] if z_in is not None else (n_new or cfg.chunk)
        guidance = cfg.guidance
        if self.n_latents == 0 and cfg.key_steps > 0:          # the keyframe
            sig = flow_sigmas(cfg.key_steps, cfg.key_strength if z_in is not None else 1.0, cfg.key_shift or cfg.shift)
            guidance = cfg.key_guidance
        else:
            sig = list(cfg.sigmas) if cfg.sigmas else flow_sigmas(cfg.steps, cfg.strength if z_in is not None else 1.0, cfg.shift)
            if cfg.motion_noise > 0 and z_in is not None and self._prev_cam is not None and not cfg.sigmas:
                d = min(1.0, (z_in[:, :1] - self._prev_cam).pow(2).mean().sqrt().item() / 0.5)   # camera latent change
                sig = flow_sigmas(cfg.steps, max(0.05, cfg.strength - cfg.motion_noise * d), cfg.shift)
        use_neg = self._text_neg is not None and guidance != 1.0
        shape = (self.zc, n_new, cfg.height // 16, cfg.width // 16)
        eps = self._noise(shape)
        if z_in is None:
            x = eps.clone()
        else:
            z_cam = z_in
            if cfg.feedback > 0 and self._prev_out is not None:
                carried = self._prev_out[:, -1:]
                if cfg.feedback_mode == "delta":
                    carried = carried + (z_cam - self._prev_cam)
                z_in = (1 - cfg.feedback) * z_cam + cfg.feedback * carried
            self._prev_cam = z_cam[:, -1:]
            x = (1 - sig[0]) * z_in + sig[0] * eps
        x = self._patchify(x)
        ref = self._patchify(z_in) if (z_in is not None and cfg.rcfg != 1.0) else None
        L = self._text[2]
        slots_hist, slot_new = self._slots()
        slots_new = list(range(slot_new, slot_new + n_new))
        self._sync(); t0 = time.perf_counter()

        exact = cfg.cache == "exact"
        if exact:
            ctx = self._text_ctx(self._text); ctx_neg = self._text_ctx(self._text_neg) if use_neg else None
            clean = torch.cat(self.hist.latents, 0) if self.hist.latents else x[:0]
            pos = self._positions(slots_hist + slots_new, L)
            pos_neg = self._positions(slots_hist + slots_new, self._text_neg[2]) if use_neg else None
        else:
            ctx = self._context(self._text, slots_hist)
            ctx_neg = self._context(self._text_neg, slots_hist) if use_neg else None
            clean = x[:0]
            pos = self._positions(slots_new, L)
            pos_neg = self._positions(slots_new, self._text_neg[2]) if use_neg else None
        n_clean = clean.shape[0]

        kv = None
        for i, s in enumerate(sig):
            s_next = sig[i + 1] if i + 1 < len(sig) else 0.0
            want_kv = (cfg.cache == "last_step") and i == len(sig) - 1
            xin = torch.cat([clean, x], 0) if n_clean else x
            v, kv_i = self._gen_forward(xin, n_clean, s, pos, ctx[0], ctx[1], want_kv)
            tm.passes += 1
            if ctx_neg is not None:
                v_neg, _ = self._gen_forward(xin, n_clean, s, pos_neg, ctx_neg[0], ctx_neg[1])
                v = v_neg + guidance * (v - v_neg); tm.passes += 1
            if ref is not None:
                v_self = (x - ref) / max(s, 1e-3)          # the velocity that would return the camera latent itself
                v = v_self + cfg.rcfg * (v - v_self)
            if want_kv:
                kv = [(k[:, n_clean:], vv[:, n_clean:]) for k, vv in kv_i]
            if cfg.sampler == "renoise" and s_next > 0:
                x0 = x - s * v
                x = (1 - s_next) * x0 + s_next * self._patchify(torch.randn(shape, generator=self.gen).to(self.device))
            else:
                x = x + (s_next - s) * v
        self._sync(); t1 = time.perf_counter(); tm.denoise += t1 - t0

        if cfg.cache == "replay":
            _, kv = self._gen_forward(x, x.shape[0], 0.0, pos, ctx[0], ctx[1], want_kv=True, want_out=False)
            tm.passes += 1
            self._sync(); tm.replay += time.perf_counter() - t1
        self._push_history(kv, x)
        z = self._unpatchify(x)
        self._prev_out = z
        return z

    @torch.no_grad()
    def step(self, frames: torch.Tensor | None) -> tuple[torch.Tensor | None, Timings]:
        """Feed camera frames [T, 3, H, W] in [0, 1] and get output frames back.

        Feed 4*chunk frames per call (the very first call may pass a single frame: a Wan-style autoencoder's first
        latent stands for one frame). Returns (frames [T', 3, H, W] in [0, 1], or None while still filling; timings).
        Pass frames=None for pure text-to-video generation of the next `chunk` latents.
        """
        tm = Timings(); self._sync(); t0 = time.perf_counter()
        z_in = None
        if frames is not None:
            if self.stae.n_frames_encoded == 0 and frames.shape[0] % 4:
                pad = 4 - frames.shape[0] % 4
                frames = torch.cat([frames[:1].expand(pad, -1, -1, -1), frames], 0)
            z = self.encode_frames(frames)
            if z is not None:
                self._pending = z if self._pending is None else torch.cat([self._pending, z], 1)
            self._sync(); tm.encode = time.perf_counter() - t0
            need = 1 if self.n_latents == 0 else self.cfg.chunk
            if self._pending is None or self._pending.shape[1] < need:
                return None, tm
            z_in, self._pending = self._pending[:, :need], (self._pending[:, need:] if self._pending.shape[1] > need else None)
        if (self.cfg.skip_static > 0 and z_in is not None and self._prev_out is not None and self._last_cam is not None
                and z_in.shape == self._last_cam.shape and (z_in - self._last_cam).pow(2).mean().sqrt().item() < self.cfg.skip_static):
            z = self._prev_out; tm.skipped = True      # nothing moved: repeat the last output, keep the history as it is
        else:
            if z_in is not None:
                self._last_cam = z_in
            z = self.denoise_latent(z_in, tm)
        self._sync(); t2 = time.perf_counter()
        out = self.decode_latent(z)
        self._sync(); t3 = time.perf_counter()
        tm.decode = t3 - t2; tm.total = t3 - t0
        return out, tm
