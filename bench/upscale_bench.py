"""Time ways to enlarge a small painted frame on the GPU, and show what each does to the picture (docs/DLSS.md).

The question: the SD engine can paint at 384 px and show 512 px (SDConfig.gen_scale 0.75). Does a hardware or learned
upscaler (NVIDIA's Video Super Resolution, Real-ESRGAN's compact nets, SPAN) do that step better or cheaper than the
repo's own "guided" upscaler or a plain filter, and could the stream be shown at 768 px for little extra time?

    python bench/upscale_bench.py --out results/upscale                    # the default clip, 360 -> 480 and 720
    python bench/upscale_bench.py --video painted.mp4 --guide camera.mp4   # real painted frames, the camera as guide
    python bench/upscale_bench.py --dry                                    # CPU, random frames, no downloads

Input: --video is a clip or a folder of pictures. It is made --small px square (default 360) and stands for the small
painting. Where the clip is at least as large as a target, the clip at the target's size is the reference.
The default clip is 832 x 480, so the defaults are 360 -> 480 (the engine's 0.75 ratio, with a reference) and 360 -> 720
(no reference: time, raw sharpness and flicker only). For the engine's exact sizes use --small 384 --targets 512,768:
right for the times, but with this clip neither target has a reference, so no psnr and no sharp_ratio.

Methods (each is skipped with a printed reason if it cannot run):
  bilinear, bicubic      torch's filters
  guided                 the engine's own (SDTurboStream._upscale): bilinear plus the guide frame's fine detail
  fsr1                   AMD FidelityFX Super Resolution 1 rewritten in torch: EASU (edge-adaptive 12-tap filter)
                         then RCAS (contrast-adaptive sharpening). No learning. Algorithm: MIT licence,
                         github.com/GPUOpen-Effects/FidelityFX-FSR (ffx_fsr1.h)
  bicubic+rcas           bicubic then the same RCAS
  srvgg-general-x4v3     Real-ESRGAN compact nets, 4x, then reduced to the target. Code and weights BSD-3-Clause,
  srvgg-animevideov3     github.com/xinntao/Real-ESRGAN (release v0.2.5.0). Loaded with the engine's own loader.
  span-2x                2xHFA2kSPAN (SPAN, arXiv 2311.12770; this checkpoint is CC-BY-4.0, trained on anime),
                         huggingface.co/Phips/2xHFA2kSPAN, loaded with spandrel (MIT; pip install spandrel)
  nvvfx-*                NVIDIA Video Effects SDK "Video Super Resolution" through its Python package
                         (pip install nvidia-vfx, import nvvfx; proprietary licence; Linux driver 570.190+, 580.82+ or
                         590.44+; RTX-class GPU with Tensor Cores, the T4 included for the non-streaming modes)

Numbers per method and target:
  ms              median milliseconds per frame, with torch.cuda.synchronize() around each call, after warm-up frames
  sharp           mean gradient magnitude of the brightness (higher = more edge contrast, also more noise)
  sharp_ratio     sharp divided by the reference's (1.0 = as crisp as the clip at that size); absent with no reference
  psnr            against the reference, dB; absent with no reference
  flicker_ratio   mean frame-to-frame change divided by bicubic's (above 1: the method adds shimmer)
With the default input the guide IS the reference at 480 px, so "guided" is flattered: its picture numbers are an
upper bound. At 720 px the guide is the 480 px clip enlarged.
Use --video painted.mp4 --guide camera.mp4 for the real case. Its time is right either way.
"""
import argparse, json, subprocess, sys, time, urllib.request
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WEIGHTS = {     # name: (URL, licence)
    "srvgg-general-x4v3": ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", "BSD-3-Clause"),
    "srvgg-animevideov3": ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth", "BSD-3-Clause"),
    "span-2x": ("https://huggingface.co/Phips/2xHFA2kSPAN/resolve/main/2xHFA2kSPAN.safetensors", "CC-BY-4.0"),
}
NVVFX_LEVELS = ("BICUBIC", "LOW", "HIGH", "ULTRA", "HIGHBITRATE_LOW", "HIGHBITRATE_HIGH", "HIGHBITRATE_ULTRA")


# ---------------------------------------------------------------- FSR 1 in torch
def _fsr_luma(x):
    """FSR's cheap brightness, [B,3,H,W] -> [B,1,H,W]."""
    return x[:, 2:3] * 0.5 + (x[:, 0:1] * 0.5 + x[:, 1:2])


def easu(x: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """FSR 1's EASU, [B,3,h,w] in 0..1 -> [B,3,H,W]. Per output pixel: 12 input pixels around it (a 4x4 block without
    its corners), an edge direction and strength from the brightness of the middle four, then a Lanczos-like kernel
    turned along the edge and narrowed across it, and the result held between the smallest and largest of the middle
    four (no ringing). Follows FsrEasuF in ffx_fsr1.h; the fast reciprocal approximations are exact divisions here."""
    B, C, h, w = x.shape
    x = x.float()
    dev = x.device
    py = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) * (h / H) - 0.5
    px = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) * (w / W) - 0.5
    fy, fx = py.floor(), px.floor()
    ppy, ppx = (py - fy)[:, None], (px - fx)[None, :]           # position inside the middle four, 0..1
    iy, ix = fy.long(), fx.long()

    def tap(dx, dy):                                            # the input pixel at (fx + dx, fy + dy), clamped
        yy = (iy + dy).clamp(0, h - 1)
        xx = (ix + dx).clamp(0, w - 1)
        return x[:, :, yy][:, :, :, xx]

    #    b c
    #  e f g h
    #  i j k l
    #    n o
    offs = {"b": (0, -1), "c": (1, -1), "e": (-1, 0), "f": (0, 0), "g": (1, 0), "h": (2, 0),
            "i": (-1, 1), "j": (0, 1), "k": (1, 1), "l": (2, 1), "n": (0, 2), "o": (1, 2)}
    col = {k: tap(*v) for k, v in offs.items()}
    lum = {k: _fsr_luma(v) for k, v in col.items()}
    dirx = torch.zeros(B, 1, H, W, device=dev)
    diry = torch.zeros_like(dirx)
    length = torch.zeros_like(dirx)

    def setf(wgt, a, b, c, d, e):                               # one of the middle four: c, with a above, b left, d right, e below
        nonlocal dirx, diry, length
        dx = d - b
        lx = (dx.abs() / torch.maximum((d - c).abs(), (c - b).abs()).clamp_min(1e-5)).clamp(0, 1)
        dy = e - a
        ly = (dy.abs() / torch.maximum((e - c).abs(), (c - a).abs()).clamp_min(1e-5)).clamp(0, 1)
        dirx = dirx + dx * wgt
        diry = diry + dy * wgt
        length = length + (lx * lx + ly * ly) * wgt

    setf((1 - ppx) * (1 - ppy), lum["b"], lum["e"], lum["f"], lum["g"], lum["j"])
    setf(ppx * (1 - ppy), lum["c"], lum["f"], lum["g"], lum["h"], lum["k"])
    setf((1 - ppx) * ppy, lum["f"], lum["i"], lum["j"], lum["k"], lum["n"])
    setf(ppx * ppy, lum["g"], lum["j"], lum["k"], lum["l"], lum["o"])
    r2 = dirx * dirx + diry * diry
    zero = r2 < 1.0 / 32768.0
    inv = torch.where(zero, torch.ones_like(r2), r2.clamp_min(1e-12).rsqrt())
    dirx = torch.where(zero, torch.ones_like(dirx), dirx) * inv
    diry = diry * inv
    length = (length * 0.5) ** 2
    stretch = (dirx * dirx + diry * diry) / torch.maximum(dirx.abs(), diry.abs())
    len_x, len_y = 1 + (stretch - 1) * length, 1 - 0.5 * length
    lob = 0.5 + ((0.25 - 0.04) - 0.5) * length
    clp = 1.0 / lob
    acc = torch.zeros(B, C, H, W, device=dev)
    wsum = torch.zeros(B, 1, H, W, device=dev)
    for k, (ox, oy) in offs.items():
        dx, dy = ox - ppx, oy - ppy
        vx = (dx * dirx + dy * diry) * len_x
        vy = (-dx * diry + dy * dirx) * len_y
        d2 = torch.minimum(vx * vx + vy * vy, clp)
        wb = (0.4 * d2 - 1) ** 2
        wa = (lob * d2 - 1) ** 2
        wk = (25.0 / 16.0 * wb - (25.0 / 16.0 - 1)) * wa
        acc = acc + col[k] * wk
        wsum = wsum + wk
    four = torch.stack([col["f"], col["g"], col["j"], col["k"]])
    return torch.minimum(four.amax(0), torch.maximum(four.amin(0), acc / wsum))


def rcas(x: torch.Tensor, stops: float = 0.2) -> torch.Tensor:
    """FSR 1's RCAS, [B,3,H,W] in 0..1, same size: sharpen with the four neighbours, as strongly as the local
    contrast allows without leaving 0..1. stops: 0 = full strength, each +1 halves it (FSR's default is 0.2)."""
    x = x.float()
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    b, d, f, h = p[..., :-2, 1:-1], p[..., 1:-1, :-2], p[..., 1:-1, 2:], p[..., 2:, 1:-1]
    mn = torch.minimum(torch.minimum(b, d), torch.minimum(f, h))
    mx = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))
    hit_min = torch.minimum(mn, x) / (4 * mx).clamp_min(1e-5)
    hit_max = (1 - torch.maximum(mx, x)) / (4 * mn - 4).clamp_max(-1e-5)
    lobe = torch.maximum(-hit_min, hit_max).amax(1, keepdim=True).clamp(-0.1875, 0) * (2.0 ** -stops)
    return ((lobe * (b + d + f + h) + x) / (4 * lobe + 1)).clamp(0, 1)


# ---------------------------------------------------------------- the methods
class Skip(Exception):
    """This method cannot run here; the message says why."""


def fetch(name: str, cache: Path) -> Path:
    url, _ = WEIGHTS[name]
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}", flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
        except Exception as e:      # noqa: BLE001
            raise Skip(f"download failed ({type(e).__name__}: {e}); get {url} by hand into {cache}") from e
    return path


def to_size(y, H, W):
    """A learned net's output [1,3,h,w] at the target size (they enlarge 2x or 4x, the target is 1.33x or 2x)."""
    if y.shape[-2:] == (H, W):
        return y
    return F.interpolate(y, size=(H, W), mode="bicubic", align_corners=False, antialias=y.shape[-1] > W)


def make_methods(args, dev, guides):
    """name -> (function(small [3,h,w] float 0..1 on dev, frame index, H, W) -> [3,H,W], note). Insertion order is
    the report's order. Anything that fails to set up goes into the second result, name -> reason."""
    from cosmos_stream import sd_engine
    half = dev.type == "cuda" and not args.no_half
    methods, skipped = {}, {}
    only = set(x for x in args.methods.split(",") if x)
    wanted = lambda name: not only or any(o == name or (name == "nvvfx" and o.startswith("nvvfx")) for o in only)
    methods["bilinear"] = (lambda s, i, H, W: F.interpolate(s[None], size=(H, W), mode="bilinear")[0], "")
    methods["bicubic"] = (lambda s, i, H, W: F.interpolate(s[None], size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)[0], "")

    cfg = sd_engine.SDConfig(upscale="guided")
    stub = SimpleNamespace(cfg=cfg, device=dev, dtype=torch.float16 if half else torch.float32, _guide_d=None)
    methods["guided"] = (lambda s, i, H, W: sd_engine.SDTurboStream._upscale(stub, s, guides[(H, W)][i]),
                         "the engine's own code; guide = " + ("--guide" if args.guide else "the reference itself (flattering)"))
    methods["fsr1"] = (lambda s, i, H, W: rcas(easu(s[None], H, W), args.rcas_stops)[0], "EASU + RCAS in torch, float32")
    methods["bicubic+rcas"] = (lambda s, i, H, W: rcas(F.interpolate(s[None], size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1), args.rcas_stops)[0], "")

    def net_method(name, net, note):
        net = net.to(dev).eval()
        if half:
            net = net.half()
        if dev.type == "cuda":
            net = net.to(memory_format=torch.channels_last)

        def run(s, i, H, W):
            x = s[None].to(next(net.parameters()).dtype)
            if dev.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            return to_size(net(x).float(), H, W).clamp(0, 1)[0]
        methods[name] = (run, note + (", fp16" if half else ", fp32"))

    cache = Path(args.cache)
    for name in ("srvgg-general-x4v3", "srvgg-animevideov3"):
        if not wanted(name):        # nothing is downloaded or installed for a method that was not asked for
            continue
        try:
            if args.dry:        # no downloads in a dry run: the same class with random weights, to prove the path
                torch.manual_seed(1)
                net = sd_engine.SRVGGCompact(64, 32 if "general" in name else 16, 4, True)
                note = "RANDOM WEIGHTS (dry run): time only"
            else:
                net = sd_engine.load_upscaler(str(fetch(name, cache)))
                note = f"4x then reduced to the target; {WEIGHTS[name][1]}"
            net_method(name, net, note)
        except Exception as e:      # noqa: BLE001
            skipped[name] = f"{type(e).__name__}: {e}"
    try:
        if not wanted("span-2x"):
            raise Skip("not asked for")
        if args.dry and not args.span:
            raise Skip("dry run: no download (pass --span FILE to test a local checkpoint)")
        try:
            import spandrel
        except Exception as e:      # noqa: BLE001
            raise Skip(f"spandrel not importable ({type(e).__name__}: {e}); pip install spandrel") from e
        path = Path(args.span) if args.span else fetch("span-2x", cache)
        desc = spandrel.ModelLoader().load_from_file(str(path))
        net_method("span-2x", desc.model, f"{desc.architecture.name} {desc.scale}x via spandrel"
                   + ("" if args.span else f"; {WEIGHTS['span-2x'][1]}, an anime model"))
    except Exception as e:      # noqa: BLE001
        skipped["span-2x"] = f"{type(e).__name__}: {e}"

    # NVIDIA Video Effects SDK: Video Super Resolution. One effect object per quality level, sized per target.
    try:
        if not wanted("nvvfx"):
            raise Skip("not asked for")
        if dev.type != "cuda":
            raise Skip("needs an NVIDIA GPU (running on " + dev.type + ")")
        if args.pip_nvvfx:
            for cmd in (["nvidia-vfx"], ["--extra-index-url", "https://pypi.nvidia.com", "nvidia-vfx"]):
                r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *cmd], capture_output=True, text=True)
                if r.returncode == 0:
                    break
                print("  pip install " + " ".join(cmd) + " failed:\n" + (r.stderr or r.stdout)[-1500:], flush=True)
        try:
            import nvvfx
        except Exception as e:      # noqa: BLE001
            raise Skip(f"import nvvfx failed ({type(e).__name__}: {e}); pip install nvidia-vfx (or run with --pip-nvvfx)") from e
        print(f"  nvvfx {getattr(nvvfx, '__version__', '?')} imported", flush=True)
        for level in [x for x in args.nvvfx_levels.split(",") if x]:
            name = "nvvfx-" + level.lower().replace("_", "-")
            try:
                q = getattr(nvvfx.VideoSuperRes.QualityLevel, level)
            except AttributeError:
                skipped[name] = f"no QualityLevel.{level} in this nvvfx"
                continue
            state = {}

            def run(s, i, H, W, q=q, state=state):
                if state.get("size") != (H, W):         # (re)build for this output size; not counted: warm-up frames absorb it
                    if state.get("fx") is not None:
                        try:
                            state["fx"].close()
                        except Exception:       # noqa: BLE001
                            pass
                    fx = nvvfx.VideoSuperRes(quality=q)
                    fx.output_width, fx.output_height = W, H
                    fx.load()
                    state.update(fx=fx, size=(H, W))
                out = state["fx"].run(s.float().contiguous())
                return torch.from_dlpack(getattr(out, "image", out)).clone().float().clamp(0, 1)
            methods[name] = (run, "NVIDIA Video Super Resolution, QualityLevel." + level)
    except Exception as e:      # noqa: BLE001
        skipped["nvvfx"] = f"{type(e).__name__}: {e}"
    return methods, skipped


# ---------------------------------------------------------------- input, numbers, sheet
def load_frames(src, n):
    """[T,3,h,w] float 0..1 at the source's own size, from a clip or a folder of pictures."""
    import numpy as np
    p = Path(src)
    if p.is_dir():
        from PIL import Image
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))[:n]
        if not files:
            raise SystemExit(f"no pictures in {p}")
        arr = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    else:
        import imageio.v3 as iio
        arr = []
        for f in iio.imiter(str(p)):
            arr.append(np.ascontiguousarray(f[..., :3]))
            if len(arr) >= n:
                break
    return torch.stack([torch.from_numpy(a) for a in arr]).permute(0, 3, 1, 2).float() / 255.0


def square(x, size):
    """Centre-crop [T,3,h,w] to a square and resize to size x size (area-averaged when shrinking)."""
    h, w = x.shape[-2:]
    s = min(h, w)
    x = x[..., (h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    if s == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=s > size).clamp(0, 1)


def grad_mean(v):
    y = 0.299 * v[:, 0] + 0.587 * v[:, 1] + 0.114 * v[:, 2]
    return ((y[:, 1:, :-1] - y[:, :-1, :-1]) ** 2 + (y[:, :-1, 1:] - y[:, :-1, :-1]) ** 2).sqrt().mean().item()


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def sheet(rows, path, crop):
    """rows: [(row label, [(label, [3,H,W])...])]. One row per target; each tile is the same centre crop at 1:1."""
    from PIL import Image, ImageDraw
    pics = []
    for row_label, tiles in rows:
        ims = []
        for label, im in tiles:
            H, W = im.shape[-2:]
            c = min(crop, H, W)
            t = im[:, (H - c) // 2:(H - c) // 2 + c, (W - c) // 2:(W - c) // 2 + c]
            pil = Image.fromarray((t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
            d = ImageDraw.Draw(pil)
            d.rectangle([0, 0, 8 + 6 * len(label), 13], fill=(0, 0, 0))
            d.text((3, 1), label, fill=(255, 255, 255))
            ims.append(pil)
        cols = min(len(ims), 6)
        lines = (len(ims) + cols - 1) // cols
        cw, ch = ims[0].width, ims[0].height
        pic = Image.new("RGB", (cols * cw, 16 + lines * ch), (0, 0, 0))
        ImageDraw.Draw(pic).text((3, 2), row_label, fill=(255, 255, 0))
        for k, im in enumerate(ims):
            pic.paste(im, ((k % cols) * cw, 16 + (k // cols) * ch))
        pics.append(pic)
    out = Image.new("RGB", (max(p.width for p in pics), sum(p.height for p in pics)), (0, 0, 0))
    y = 0
    for p in pics:
        out.paste(p, (0, y))
        y += p.height
    out.save(path, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", default=str(ROOT / "bench/clips/webcam_person.mp4"), help="clip or folder of pictures: the small painting's stand-in")
    ap.add_argument("--guide", default="", help="clip or folder for the guided upscaler's guide (the camera); default: the reference")
    ap.add_argument("--small", type=int, default=360)
    ap.add_argument("--targets", default="480,720")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--warmup", type=int, default=4, help="untimed calls per method and target")
    ap.add_argument("--methods", default="", help="comma list to run only some (names as printed)")
    ap.add_argument("--out", default="results/upscale")
    ap.add_argument("--cache", default=str(Path.home() / ".cache/upscale_bench"))
    ap.add_argument("--span", default="", help="a local SPAN (or any spandrel-loadable) checkpoint instead of the default download")
    ap.add_argument("--nvvfx-levels", default="BICUBIC,LOW,HIGH,ULTRA,HIGHBITRATE_HIGH", help="from: " + ",".join(NVVFX_LEVELS))
    ap.add_argument("--pip-nvvfx", action="store_true", help="try 'pip install nvidia-vfx' first and print the error if it fails")
    ap.add_argument("--rcas-stops", type=float, default=0.2)
    ap.add_argument("--no-half", action="store_true", help="learned nets in fp32 on the GPU")
    ap.add_argument("--crop", type=int, default=256, help="side of the 1:1 crop in the sheet")
    ap.add_argument("--device", default="")
    ap.add_argument("--dry", action="store_true", help="random frames, 6 of them, no downloads: proves the script runs")
    args = ap.parse_args()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    targets = [int(t) for t in args.targets.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    info = {"device": str(dev), "torch": torch.__version__}
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        try:
            info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                            capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:       # noqa: BLE001
            pass
    print(json.dumps(info), flush=True)

    if args.dry:
        torch.manual_seed(0)
        n = min(args.frames, 6)
        base = F.interpolate(torch.rand(n, 3, 24, 24), size=(800, 800), mode="bicubic", align_corners=False)
        src = (base + 0.05 * F.interpolate(torch.rand(n, 3, 200, 200), size=(800, 800), mode="bilinear")).clamp(0, 1)
        src_name = "random frames (dry run)"
    else:
        src = load_frames(args.video, args.frames)
        src_name = args.video
    side = min(src.shape[-2:])
    small = square(src, args.small).to(dev)
    refs, guides = {}, {}
    gsrc = load_frames(args.guide, args.frames) if args.guide else src
    if gsrc.shape[0] < small.shape[0]:
        raise SystemExit(f"--guide has {gsrc.shape[0]} frames, --video {small.shape[0]}")
    for t in targets:
        if side >= t:
            refs[t] = square(src, t).to(dev)
        guides[(t, t)] = square(gsrc[:small.shape[0]], t).to(dev)
    T = small.shape[0]
    print(f"input: {src_name}, {T} frames, {tuple(src.shape[-2:])} -> small {args.small} px; targets {targets}; "
          f"reference at {sorted(refs) or 'no size (clip smaller than every target)'}", flush=True)

    with torch.inference_mode():
        methods, skipped = make_methods(args, dev, guides)
        if args.methods:
            want = set(args.methods.split(","))
            methods = {k: v for k, v in methods.items() if k in want}
            skipped = {k: v for k, v in skipped.items() if "not asked for" not in v}
        results, rows = [], []
        for t in targets:
            tiles = [("small, nearest", F.interpolate(small[T // 2][None], size=(t, t), mode="nearest")[0])]
            if t in refs:
                tiles.append(("reference", refs[t][T // 2]))
            ref_sharp = grad_mean(refs[t]) if t in refs else None
            bic_flicker = None
            for name, (fn, note) in methods.items():
                try:
                    for i in range(min(args.warmup, T)):
                        fn(small[i], i, t, t)
                    sync(dev)
                    ms, outs = [], []
                    for i in range(T):
                        sync(dev)
                        t0 = time.perf_counter()
                        y = fn(small[i], i, t, t)
                        sync(dev)
                        ms.append((time.perf_counter() - t0) * 1000)
                        outs.append(y.float())
                    v = torch.stack(outs)
                    if v.shape[-2:] != (t, t):
                        raise RuntimeError(f"gave {tuple(v.shape[-2:])}, wanted {(t, t)}")
                except Exception as e:      # noqa: BLE001
                    skipped[f"{name}@{t}"] = f"{type(e).__name__}: {str(e)[:400]}"
                    print(f"  {name} -> {t}: FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
                    continue
                ms.sort()
                r = {"method": name, "small": args.small, "target": t, "ms": round(ms[len(ms) // 2], 3),
                     "ms_mean": round(sum(ms) / len(ms), 3), "ms_p90": round(ms[min(len(ms) - 1, int(len(ms) * 0.9))], 3),
                     "sharp": round(grad_mean(v), 5)}
                if ref_sharp:
                    r["sharp_ratio"] = round(r["sharp"] / max(ref_sharp, 1e-8), 3)
                    r["psnr"] = round((-10 * torch.log10(((v - refs[t]) ** 2).mean().clamp_min(1e-10))).item(), 2)
                if T > 1:
                    fl = (v[1:] - v[:-1]).abs().mean().item()
                    if name == "bicubic":
                        bic_flicker = fl
                    if bic_flicker:
                        r["flicker_ratio"] = round(fl / max(bic_flicker, 1e-8), 3)
                if note:
                    r["note"] = note
                results.append(r)
                tiles.append((f"{name} {r['ms']:.1f}ms", v[T // 2].cpu()))
                print(f"  {name:22s} {args.small}->{t}: {r['ms']:8.2f} ms  sharp {r['sharp']:.4f}"
                      + (f"  ratio {r['sharp_ratio']:.2f}  psnr {r['psnr']:.1f}" if "psnr" in r else "")
                      + (f"  flicker {r['flicker_ratio']:.2f}" if "flicker_ratio" in r else ""), flush=True)
            rows.append((f"{args.small} -> {t} px, centre crop at 1:1 ({src_name})", [(a, b.cpu()) for a, b in tiles]))
    for k, why in skipped.items():
        print(f"  skipped {k}: {why}", flush=True)
    sheet(rows, str(out / "upscale_sheet.jpg"), args.crop)
    doc = {"info": info, "input": src_name, "frames": T, "dry": args.dry, "guide": args.guide or "the reference (flattering for guided)",
           "weights": {k: {"url": u, "licence": lic} for k, (u, lic) in WEIGHTS.items()},
           "results": results, "skipped": skipped}
    (out / "upscale_bench.json").write_text(json.dumps(doc, indent=1))
    print(f"wrote {out / 'upscale_bench.json'} and {out / 'upscale_sheet.jpg'}", flush=True)


if __name__ == "__main__":
    main()
