"""Is the SD-Turbo engine's base speed what the hardware allows? Time every part alone, then the engine.

    python bench/sd_sanity.py --out results/sd_sanity_t4.json            # a Colab T4 with the real weights
    python bench/sd_sanity.py --dry --out /tmp/sd_sanity_dry.json        # CPU, tiny random models, checks the script

Each row is the median of --iters calls (default 50) after --warmup calls (default 5), with a CUDA synchronize before
the clock starts and before it stops. Sizes are the engine's: 512 x 512 picture, 64 x 64 latent, batch 1, fp16.
Model ids are read from SDTurboStream's own defaults, so this file cannot drift from the engine.

Rows (docs/SD_BASELINE.md says what to expect from each):
  sdpa / manual_attention      one attention call of the UNet's largest size, fused kernel against matmul + softmax
  unet                         the bare UNet, diffusers' stock attention (scaled_dot_product_attention), NCHW
  unet_channels_last           the same in NHWC
  unet_cudnn_benchmark         NHWC with torch.backends.cudnn.benchmark on
  unet_compile_default         torch.compile(unet), NHWC
  unet_compile_reduce_overhead torch.compile(unet, mode="reduce-overhead") (CUDA graphs), NHWC
  controlnet                   the depth ControlNet alone
  unet_controlnet              ControlNet, then the UNet with its residuals (what one frame needs), NCHW
  unet_controlnet_channels_last
  taesd_encode, taesd_decode
  depth_net_364, depth_net_266 Depth Anything V2 Small alone at the two input sizes the engine uses
  depth_estimator              the engine's DepthEstimator call (resize, network, range, resize back)
  engine_*                     SDTurboStream.step() on one frame: at defaults, without the bank, without the
                               ControlNet (and so without the depth estimate), without both, with channels_last,
                               with preset fast, and at defaults with cudnn.benchmark on. Stage times are the engine's.
  unet_again                   the first UNet row once more at the end: if it is slower, the card slowed down
                               during the run (heat or power limit) and rows far apart are not comparable
  unet_tensorrt                the bare UNet as a TensorRT engine, if torch_tensorrt (or onnx + tensorrt) imports.
                               torch-tensorrt pins a PyTorch release, so on Colab this row needs the separate
                               environment of bench/trt_env.sh:  /content/trtenv/bin/python bench/sd_sanity.py --only trt

Never run on a GPU: written and checked on a CPU with tiny models (--dry). The TensorRT part has never run at all;
the onnx + tensorrt fallback is written from the TensorRT 10 Python API and may need changes. Every row is in a
try/except: a row that fails is reported with its error and the run goes on.
"""
import argparse, inspect, json, platform, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GROUPS = ("attn", "unet", "compile", "control", "vae", "depth", "engine", "trt")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="sd_sanity.json")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--size", type=int, default=512, help="picture side in pixels (a multiple of 64)")
    ap.add_argument("--dry", action="store_true", help="CPU, float32, tiny random models, 64 px, 3 iterations: checks the script, not the speed")
    ap.add_argument("--only", default="", help=f"comma list of groups to run (default all): {', '.join(GROUPS)}")
    ap.add_argument("--skip", default="", help="comma list of groups to leave out")
    ap.add_argument("--trt", default="auto", choices=("auto", "torch_tensorrt", "onnx"), help="which TensorRT route to try")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------------------------- timing
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def stats(ms):
    s = sorted(ms)
    return {"ms": round(s[len(s) // 2], 3), "mean": round(sum(s) / len(s), 3), "min": round(s[0], 3),
            "p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], 3), "n": len(s)}


@torch.no_grad()
def bench(fn, device, iters, warmup):
    """Median and friends, in ms, of fn() over `iters` calls after `warmup` calls."""
    for _ in range(warmup):
        fn()
    ms = []
    for _ in range(iters):
        sync(device); t = time.perf_counter()
        fn()
        sync(device); ms.append((time.perf_counter() - t) * 1000)
    return stats(ms)


def smi():
    """Temperature, power and load from nvidia-smi, field by field (a field this driver does not know is left out)."""
    out = {}
    for f in ("temperature.gpu", "power.draw", "power.limit", "utilization.gpu", "memory.used", "clocks_throttle_reasons.active"):
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                out[f] = r.stdout.strip().splitlines()[0]
        except Exception:      # noqa: BLE001 - no nvidia-smi here
            break
    return out


def environment(device):
    info = {"torch": torch.__version__, "python": platform.python_version(), "device": str(device),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark), "threads": torch.get_num_threads()}
    for name in ("diffusers", "transformers", "torch_tensorrt", "tensorrt", "onnx", "xformers"):
        try:
            info[name] = __import__(name).__version__
        except Exception as e:      # noqa: BLE001
            info[name] = f"not importable ({type(e).__name__})"
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        info |= {"gpu": torch.cuda.get_device_name(0), "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
                 "gpu_memory_gb": round(p.total_memory / 2**30, 1), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                 # PyTorch has no call that says which attention kernel ran. These say which ones are allowed; the
                 # "sdpa" and "manual_attention" rows say whether the fused one is in fact faster here.
                 "sdpa_flash_allowed": bool(torch.backends.cuda.flash_sdp_enabled()),
                 "sdpa_mem_efficient_allowed": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                 "sdpa_math_allowed": bool(torch.backends.cuda.math_sdp_enabled()), "nvidia_smi_start": smi()}
    else:
        info["gpu"] = "none (CPU)" if device.type == "cpu" else device.type
    try:
        info["cpu_count"] = __import__("os").cpu_count()
    except Exception:      # noqa: BLE001
        pass
    return info


# ---------------------------------------------------------------------------------------------- models
class StubTok:
    """The tests' stand-in tokenizer (tests/test_sd_speed.py)."""
    model_max_length, bos_token_id, eos_token_id, pad_token_id = 77, 1, 2, 0

    def __call__(self, text, padding=None, max_length=None, truncation=None, return_tensors=None, add_special_tokens=True):
        import re, zlib
        ids = [3 + zlib.crc32(w.encode()) % 900 for w in re.findall(r"[a-z]+|\d|[^\sa-z\d]+", text.lower())]
        if add_special_tokens:
            ids = [1] + ids[:75] + [2]
            ids += [0] * (77 - len(ids))
        return SimpleNamespace(input_ids=torch.tensor([ids]) if return_tensors == "pt" else ids)


class StubVAE(torch.nn.Module):
    """8x down to 4 channels and back, with TAESD's interface (the tests' stand-in)."""

    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Conv2d(3, 4, 8, stride=8)
        self.dec = torch.nn.ConvTranspose2d(4, 3, 8, stride=8)

    def encode(self, x):
        return SimpleNamespace(latents=self.enc(x))

    def decode(self, z):
        return SimpleNamespace(sample=self.dec(z))


class StubDepthNet(torch.nn.Module):
    """pixel_values [B,3,h,w] -> .predicted_depth [B,h/14,w/14], the depth network's interface."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 14, stride=14)

    def forward(self, pixel_values):
        return SimpleNamespace(predicted_depth=self.conv(pixel_values)[:, 0])


def tiny_engine(size):
    """The engine on the tiny random models of tests/test_sd_speed.py (CPU, float32). No download."""
    from diffusers import ControlNetModel, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel
    from cosmos_stream.depth import DepthEstimator
    from cosmos_stream.sd_engine import SDConfig, SDTurboStream
    D = 32
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=D, attention_head_dim=8, norm_num_groups=8, use_linear_projection=True).eval()
    cn = ControlNetModel(in_channels=4, block_out_channels=(32, 64), layers_per_block=1, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                         cross_attention_dim=D, attention_head_dim=8, norm_num_groups=8, use_linear_projection=True,
                         conditioning_embedding_out_channels=(8, 16, 16, 32)).eval()
    for m in list(cn.controlnet_down_blocks) + [cn.controlnet_mid_block, cn.controlnet_cond_embedding.conv_out]:
        torch.nn.init.normal_(m.weight, std=0.2)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=1000, hidden_size=D, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                        max_position_embeddings=77, bos_token_id=1, eos_token_id=2, pad_token_id=0)).eval()
    depth = DepthEstimator.__new__(DepthEstimator)      # the real estimator's code around a stand-in network
    depth.device, depth.dtype, depth.ema, depth.range, depth.size = torch.device("cpu"), torch.float32, 0.6, None, 0
    depth.mean, depth.std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    depth.net = StubDepthNet().eval()
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    return SDTurboStream.from_parts(SDConfig(width=size, height=size), "cpu", torch.float32, unet, cn, StubVAE().eval(), StubTok(), text,
                                    depth, torch.cumprod(1 - betas, 0))


def engine_ids():
    """The model ids the engine loads when it is given none: SDTurboStream.__init__'s defaults."""
    from cosmos_stream.sd_engine import SDTurboStream
    p = inspect.signature(SDTurboStream.__init__).parameters
    return {k: p[k].default for k in ("model", "controlnet", "taesd", "depth_model")}


# ---------------------------------------------------------------------------------------------- the run
def main(argv=None):
    args = parse_args(argv)
    from cosmos_stream.sd_engine import SDConfig, SDTurboStream
    if args.dry:
        args.iters, args.warmup, args.size = min(args.iters, 3), min(args.warmup, 1), 64
        torch.set_num_threads(1)
    only = {g for g in args.only.split(",") if g} or set(GROUPS)
    skip = {g for g in args.skip.split(",") if g}
    bad = (only | skip) - set(GROUPS)
    if bad:
        raise SystemExit(f"unknown group(s) {sorted(bad)}; have {', '.join(GROUPS)}")
    want = lambda g: g in only and g not in skip
    S, I, W = args.size, args.iters, args.warmup

    t0 = time.time()
    if args.dry:
        eng, ids = tiny_engine(S), {"model": "tiny random UNet", "controlnet": "tiny random ControlNet", "taesd": "stub", "depth_model": "stub"}
    else:
        ids = engine_ids()
        eng = SDTurboStream(SDConfig(width=S, height=S), device=args.device)
    dev, dt = eng.device, eng.dtype
    res = {"what": "bench/sd_sanity.py: each part of the SD-Turbo engine timed alone, then the engine", "dry": bool(args.dry),
           "models": ids, "size": S, "dtype": str(dt), "iters": I, "warmup": W, "load_s": round(time.time() - t0, 1),
           "env": environment(dev), "rows": {}}
    rows = res["rows"]
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1), flush=True)

    def save():
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))

    def row(name, fn, note="", iters=None, **extra):
        """Time fn and store the row; an exception becomes the row's error."""
        try:
            r = bench(fn, dev, iters or I, W)
        except Exception as e:      # noqa: BLE001 - one failed row must not stop the others
            r = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
            traceback.print_exc()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        r |= ({"note": note} if note else {}) | extra
        rows[name] = r
        print(f"{name:34s} {r.get('ms', 'FAILED')}   {r.get('error', '')}", flush=True)
        save()
        return r

    # ---- inputs, shaped as the engine shapes them
    eng.set_prompt("a photograph, natural light, sharp focus, realistic, a person sitting at a desk in a room")
    emb = eng._emb
    g = torch.Generator().manual_seed(0)
    L = S // 8
    x = torch.randn(1, 4, L, L, generator=g).to(dev, dt)
    img = (torch.rand(1, 3, S, S, generator=g) * 2 - 1).to(dev, dt)
    cond = torch.rand(1, 3, S, S, generator=g).to(dev, dt)
    tt = torch.tensor([799], device=dev)
    unet, cn, vae = eng.unet, eng.cn, eng.vae
    res["shapes"] = {"latent": list(x.shape), "text": list(emb.shape), "timestep": 799}
    res["params_million"] = {k: round(sum(p.numel() for p in m.parameters()) / 1e6, 1)
                             for k, m in (("unet", unet), ("controlnet", cn), ("taesd", vae), ("depth", getattr(eng.depth, "net", None)))
                             if isinstance(m, torch.nn.Module)}

    def layout(fmt):
        for m in (unet, cn, vae):
            if isinstance(m, torch.nn.Module):
                m.to(memory_format=fmt)
        eng._nhwc = fmt == torch.channels_last       # keep the engine's own record of the layout true

    # The engine put its bank processors on the UNet's self-attention. The bare rows use diffusers' stock one.
    from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0
    engine_procs = dict(unet.attn_processors)
    unet.set_attn_processor(AttnProcessor2_0())

    def f_unet(m=None):
        return (m or unet)(x, tt, encoder_hidden_states=emb, return_dict=False)[0]

    def f_cn():
        return cn(x, tt, encoder_hidden_states=emb, controlnet_cond=cond, conditioning_scale=1.0, return_dict=False)

    def f_both():
        down, mid = f_cn()
        return unet(x, tt, encoder_hidden_states=emb, down_block_additional_residuals=down, mid_block_additional_residual=mid,
                    return_dict=False)[0]

    with torch.no_grad():                # first calls pay for start-up (cuDNN picks, allocator growth): not any row's cost
        for _ in range(3 if args.dry else 10):
            f_both() if cn is not None else f_unet()

    if want("attn"):
        heads, d = (5, 64) if not args.dry else (2, 8)       # SD 2.1's first block: 320 channels, 5 heads of 64, L*L tokens
        q = torch.randn(1, heads, L * L, d, generator=g).to(dev, dt)
        row("sdpa", lambda: F.scaled_dot_product_attention(q, q, q), f"one self-attention call, {L * L} tokens, {heads} heads")
        row("manual_attention", lambda: torch.softmax(q @ q.transpose(-1, -2) / d ** 0.5, -1) @ q,
            "the same as matmul + softmax; if this is not slower than sdpa, the fused kernel is not in use")

    if want("unet"):
        layout(torch.contiguous_format)
        row("unet", f_unet, "bare UNet, NCHW, stock attention")
        layout(torch.channels_last)
        row("unet_channels_last", f_unet)
        old = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True
        row("unet_cudnn_benchmark", f_unet, "channels_last + cudnn.benchmark")
        torch.backends.cudnn.benchmark = old
        layout(torch.contiguous_format)

    if want("compile"):
        layout(torch.channels_last)
        for name, kw in (("unet_compile_default", {}), ("unet_compile_reduce_overhead", {"mode": "reduce-overhead"})):
            if args.dry:
                kw = {"backend": "aot_eager"}        # the dry run checks the call, not a C++ build
            try:
                t = time.time()
                cu = torch.compile(unet, **kw)
                with torch.no_grad():
                    for _ in range(3):
                        f_unet(cu)
                sync(dev)
                build = round(time.time() - t, 1)
                row(name, lambda cu=cu: f_unet(cu), "channels_last" + (", backend aot_eager (dry run)" if args.dry else ""), build_s=build)
            except Exception as e:      # noqa: BLE001
                rows[name] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}; print(name, "FAILED", rows[name]["error"], flush=True); save()
            finally:
                cu = None
                try:
                    torch._dynamo.reset()
                except Exception:      # noqa: BLE001
                    pass
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        layout(torch.contiguous_format)

    if want("control") and cn is not None:
        row("controlnet", f_cn, "the depth ControlNet alone, NCHW")
        row("unet_controlnet", f_both, "ControlNet, then the UNet with its residuals, NCHW")
        layout(torch.channels_last)
        row("unet_controlnet_channels_last", f_both)
        layout(torch.contiguous_format)

    if want("vae"):
        z = torch.randn(1, 4, L, L, generator=g).to(dev, dt)
        row("taesd_encode", lambda: vae.encode(img).latents)
        row("taesd_decode", lambda: vae.decode(z).sample)

    if want("depth") and eng.depth is not None:
        dep = eng.depth
        for side in (364, 266) if not args.dry else (56, 28):
            pv = torch.randn(1, 3, side, side, generator=g).to(dev, dt)
            row(f"depth_net_{side}", lambda pv=pv: dep.net(pixel_values=pv).predicted_depth, f"depth network alone, {side} x {side} input")
        frame = torch.rand(3, S, S, generator=g).to(dev)
        dep.size = 0

        def f_dep():
            dep.reset()
            return dep(frame)
        row("depth_estimator", f_dep, "the engine's whole depth call for one frame (364 px input at 512 px)")

    # ---- the engine itself
    unet.set_attn_processor(dict(engine_procs))       # a copy: diffusers empties the dict it is given
    if want("engine"):
        frames = [torch.rand(1, 3, S, S, generator=g) for _ in range(8)]       # all different: skip_similar never fires
        plans = [("engine_default", {}, False),
                 ("engine_no_bank", {"bank": "none"}, False),
                 ("engine_no_control", {"control": "none"}, False),
                 ("engine_bare", {"bank": "none", "control": "none"}, False),
                 ("engine_channels_last", {"channels_last": True}, False),
                 ("engine_fast", {"preset": "fast"}, False),
                 ("engine_default_cudnn_benchmark", {}, True),
                 ("engine_default_again", {}, False)]
        for name, opts, cudnn_on in plans:
            old = torch.backends.cudnn.benchmark
            try:
                torch.backends.cudnn.benchmark = cudnn_on
                eng.cfg = SDConfig(width=S, height=S, **opts)
                eng.reset(); eng._compile_failed = False; eng._compiled.clear()
                eng.set_prompt(eng.prompt)
                for i in range(max(W, 3)):
                    eng.step(frames[i % 8])
                ms, tms = [], []
                for i in range(I):
                    sync(dev); t = time.perf_counter()
                    _, tm = eng.step(frames[i % 8])
                    sync(dev); ms.append((time.perf_counter() - t) * 1000); tms.append(tm)
                r = stats(ms)
                mean = lambda k: round(sum(getattr(t, k, 0.0) for t in tms) / len(tms) * 1000, 2)
                r |= {"fps": round(1000 / r["mean"], 2), "config": opts,
                      "stages_ms": {"encode_and_depth": mean("encode"), "unet_and_controlnet": mean("denoise"), "decode": mean("decode")},
                      "skipped_frames": int(sum(getattr(t, "skips", 0) for t in tms))}
                r["stages_ms"]["other"] = round(r["mean"] - sum(r["stages_ms"].values()), 2)      # upload of the frame, bookkeeping
                if cudnn_on:
                    r["note"] = "cudnn.benchmark on"
            except Exception as e:      # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {str(e)[:400]}", "config": opts}
                traceback.print_exc()
            finally:
                torch.backends.cudnn.benchmark = old
            rows[name] = r
            print(f"{name:34s} {r.get('ms', 'FAILED')}   {r.get('stages_ms', r.get('error', ''))}", flush=True)
            save()
        eng.cfg = SDConfig(width=S, height=S); eng.reset()

    # ---- drift check, then TensorRT (last: it changes the attention processors and can take minutes to build)
    unet.set_attn_processor(AttnProcessor2_0())
    layout(torch.contiguous_format)
    if want("unet"):
        row("unet_again", f_unet, "the first UNet row again; slower here means the card slowed down during the run")
    if want("trt"):
        rows["unet_tensorrt"] = tensorrt_row(unet, x, tt, emb, dev, I, W, args, AttnProcessor)
        print(f"{'unet_tensorrt':34s} {rows['unet_tensorrt'].get('ms', 'skipped or failed')}   "
              f"{rows['unet_tensorrt'].get('skipped', rows['unet_tensorrt'].get('error', ''))}", flush=True)
    unet.set_attn_processor(dict(engine_procs))       # a copy: diffusers empties the dict it is given

    if dev.type == "cuda":
        res["env"]["nvidia_smi_end"] = smi()
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["derived"] = derived(rows)
    save()
    text = table(res)
    Path(args.out).with_suffix(".txt").write_text(text)
    print("\n" + text, flush=True)
    print("SANITY_DONE", flush=True)
    return res


def derived(rows):
    """The differences a reader wants, from the medians. A missing row leaves its entry out."""
    ms = lambda k: rows.get(k, {}).get("ms")
    out = {}

    def put(name, a, b, f):
        if ms(a) is not None and ms(b) is not None:
            out[name] = round(f(ms(a), ms(b)), 3)
    put("controlnet_adds_ms", "unet_controlnet", "unet", lambda a, b: a - b)
    put("controlnet_as_share_of_unet", "controlnet", "unet", lambda a, b: a / b)
    put("channels_last_speedup", "unet", "unet_channels_last", lambda a, b: a / b)
    put("compile_default_speedup_over_channels_last", "unet_channels_last", "unet_compile_default", lambda a, b: a / b)
    put("compile_reduce_overhead_speedup_over_channels_last", "unet_channels_last", "unet_compile_reduce_overhead", lambda a, b: a / b)
    put("tensorrt_speedup_over_eager_nchw", "unet", "unet_tensorrt", lambda a, b: a / b)
    put("tensorrt_speedup_over_compile_default", "unet_compile_default", "unet_tensorrt", lambda a, b: a / b)
    put("sdpa_speedup_over_manual", "manual_attention", "sdpa", lambda a, b: a / b)
    put("bank_costs_ms", "engine_default", "engine_no_bank", lambda a, b: a - b)
    put("control_and_depth_cost_ms", "engine_default", "engine_no_control", lambda a, b: a - b)
    put("engine_channels_last_speedup", "engine_default", "engine_channels_last", lambda a, b: a / b)
    put("engine_cudnn_benchmark_speedup", "engine_default", "engine_default_cudnn_benchmark", lambda a, b: a / b)
    put("drift_unet_end_over_start", "unet_again", "unet", lambda a, b: a / b)
    put("drift_engine_end_over_start", "engine_default_again", "engine_default", lambda a, b: a / b)
    # what the engine adds on top of its parts: the same work, timed alone
    parts = [ms(k) for k in ("unet_controlnet", "taesd_encode", "taesd_decode", "depth_estimator")]
    if all(p is not None for p in parts) and ms("engine_default") is not None:
        out["sum_of_parts_ms"] = round(sum(parts), 3)
        out["engine_default_minus_parts_ms"] = round(ms("engine_default") - sum(parts), 3)
    return out


def table(res):
    env = res["env"]
    lines = [f"sd_sanity  gpu: {env.get('gpu')}  torch {env.get('torch')}  {res['size']} px  {res['dtype']}  "
             f"median of {res['iters']} after {res['warmup']} warm-up" + ("  [DRY RUN: tiny models, numbers mean nothing]" if res["dry"] else ""),
             f"attention kernels allowed: flash {env.get('sdpa_flash_allowed', 'n/a')}, mem-efficient {env.get('sdpa_mem_efficient_allowed', 'n/a')}, "
             f"math {env.get('sdpa_math_allowed', 'n/a')}; cudnn.benchmark {env.get('cudnn_benchmark')}", "",
             f"{'row':34s} {'ms':>9s} {'p95':>9s} {'fps':>7s}  note"]
    for name, r in res["rows"].items():
        if "ms" in r:
            st = r.get("stages_ms")
            note = r.get("note", "") or (f"enc+depth {st['encode_and_depth']}  unet+cn {st['unet_and_controlnet']}  dec {st['decode']}  other {st['other']}" if st else "")
            if "build_s" in r:
                note += f"  (build {r['build_s']} s)"
            lines.append(f"{name:34s} {r['ms']:9.2f} {r['p95']:9.2f} {1000 / r['ms']:7.1f}  {note}")
        else:
            lines.append(f"{name:34s} {'-':>9s} {'-':>9s} {'-':>7s}  {r.get('skipped') or r.get('error', '')}"[:240])
    if res.get("derived"):
        lines += ["", "derived:"] + [f"  {k:52s} {v}" for k, v in res["derived"].items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- TensorRT (never run)
class UNetOnly(torch.nn.Module):
    def __init__(self, unet):
        super().__init__(); self.unet = unet

    def forward(self, x, t, emb):
        return self.unet(x, t, encoder_hidden_states=emb, return_dict=False)[0]


def tensorrt_row(unet, x, tt, emb, dev, iters, warmup, args, manual_processor):
    """The bare UNet as a TensorRT engine. -> a row, or {"skipped": why}. Fixed shapes, fp16.
    Attention is written out as matmul + softmax first: on a T4, TensorRT's fused attention layer refused to build
    ("IAttention must be used on GPUs with CUDA capability 8.0 or higher", results/round2/tensorrt_fused_attention_t4.json)."""
    if dev.type != "cuda":
        return {"skipped": "TensorRT needs a CUDA device"}
    have = {}
    for name in ("torch_tensorrt", "tensorrt", "onnx"):
        try:
            have[name] = __import__(name)
        except Exception as e:      # noqa: BLE001
            have[name] = None
    routes = [r for r in (["torch_tensorrt", "onnx"] if args.trt == "auto" else [args.trt])
              if (r == "torch_tensorrt" and have["torch_tensorrt"]) or (r == "onnx" and have["tensorrt"] and have["onnx"])]
    if not routes:
        return {"skipped": "neither torch_tensorrt nor onnx + tensorrt imports here (see bench/trt_env.sh)"}
    unet.set_attn_processor(manual_processor())
    core = UNetOnly(unet).eval()
    t = tt.float()                       # a float timestep: the UNet casts it anyway, and TensorRT has no use for int64
    with torch.no_grad():
        ref = core(x, t, emb).float()
    out = {"note": "attention as matmul + softmax", "errors": {}}
    out["eager_manual_attention_ms"] = bench(lambda: core(x, t, emb), dev, iters, warmup)["ms"]
    for route in routes:
        try:
            t0 = time.time()
            fn = _trt_torch(core, (x, t, emb)) if route == "torch_tensorrt" else _trt_onnx(core, (x, t, emb), Path(args.out).with_suffix(".onnx_tmp"))
            with torch.no_grad():
                y = fn(x, t, emb)
            y = y[0] if isinstance(y, (tuple, list)) else y
            out |= {"route": route, "build_s": round(time.time() - t0, 1), "rel_err": float((y.float() - ref).norm() / ref.norm())}
            out |= bench(lambda: fn(x, t, emb), dev, iters, warmup)
            return out
        except Exception as e:      # noqa: BLE001
            out["errors"][route] = f"{type(e).__name__}: {str(e)[:600]}"
            traceback.print_exc()
            torch.cuda.empty_cache()
    out["error"] = "; ".join(f"{k}: {v}" for k, v in out["errors"].items())[:900]
    return out


def _trt_torch(core, inputs):
    """Torch-TensorRT, the call that built an engine for this project before (bench/trt_attempt.py)."""
    import torch_tensorrt
    ep = torch.export.export(core, inputs)
    trt = torch_tensorrt.dynamo.compile(ep, inputs=list(inputs), use_explicit_typing=True, min_block_size=1, truncate_double=True,
                                        immutable_weights=True, optimization_level=3)
    try:
        torch_tensorrt.runtime.set_cudagraphs_mode(True)
    except Exception:      # noqa: BLE001 - older releases
        pass
    return trt


def _trt_onnx(core, inputs, workdir):
    """ONNX export, then TensorRT's own builder. Written from the TensorRT 10 Python API; never run."""
    import tensorrt as trt
    workdir.mkdir(parents=True, exist_ok=True)
    path = str(workdir / "unet.onnx")
    names = ["sample", "timestep", "text"]
    try:
        torch.onnx.export(core, inputs, path, input_names=names, output_names=["out"], opset_version=17, dynamo=False)
    except TypeError:                   # a PyTorch without the `dynamo` argument
        torch.onnx.export(core, inputs, path, input_names=names, output_names=["out"], opset_version=17)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    network = builder.create_network(1 << int(flag) if flag is not None else 0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(path):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    if hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT returned no engine")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    io = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    ins = [n for n in io if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outs = [n for n in io if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    to_torch = lambda n: torch.from_numpy(__import__("numpy").zeros(1, dtype=trt.nptype(engine.get_tensor_dtype(n)))).dtype
    bufs = {n: torch.empty(tuple(engine.get_tensor_shape(n)), dtype=to_torch(n), device="cuda") for n in outs}
    keep = {"engine": engine, "plan": plan}

    def run(*a):
        held = [v.to(to_torch(n)).contiguous() for n, v in zip(ins, a)]       # ins come back in export order
        for n, v in zip(ins, held):
            ctx.set_tensor_address(n, v.data_ptr())
        for n in outs:
            ctx.set_tensor_address(n, bufs[n].data_ptr())
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execute failed")
        torch.cuda.current_stream().synchronize()
        return bufs[outs[0]]
    run.keep = keep
    return run


if __name__ == "__main__":
    main()
