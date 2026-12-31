"""low_ram loading (cosmos_stream/engine.py): the model is built without weights and every tensor goes from the
safetensors files straight to the device; the text tower is never resident, its layers pass through one at a time
per prompt. On the small random Nano-shaped model (CPU), against the normal load:

  1. a TransferStream stream with a prompt change in the middle, and frames through the autoencoder: bit-identical
     latents, history cache, text cache and frames, in float32 and in a 16-bit dtype (which also checks the cast and the
     time embedder that stays in float32). The low_ram engine reads a checkpoint split into several shards.
  2. the plain CosmosStream with guidance (the negative prompt runs the text tower a second time).
  3. what is in memory: after set_prompt only the generation tower and the shared tensors; during it one text layer.
  4. the fallback when a text layer does not fit next to the generation tower (an out-of-memory error is injected):
     the generation tower is freed, the prompt runs, the tower is read back; same numbers. With changed weights
     (LoRA, quantisation) the tower refuses to leave.
  5. peak resident memory of a fresh process, normal against low_ram, on a model whose checkpoint is a few hundred MB.

    python tests/test_low_ram_load.py --tokenizer-from <dir with Nano's text_tokenizer/ and vae/config.json> --taehv <taehv dir>
"""
import argparse, json, resource, shutil, subprocess, sys, tempfile
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer-from", required=True); ap.add_argument("--taehv", required=True)
ap.add_argument("--child", default="", help="internal: 'normal' or 'low_ram', measure one load in this process")
ap.add_argument("--model", default=""); ap.add_argument("--warm", default="")
a = ap.parse_args()
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.transfer_engine import TransferStream, TransferConfig

BASE = dict(width=128, height=64, fps=30, steps=4, window=3, sink=1, control="given")
PROMPT, PROMPT2 = "A wooden room with a red ball on a table.", "A stone hall with a blue cube on the floor."


def rss_mb() -> float:
    """Peak resident memory of this process. Linux hands ru_maxrss down from the parent that started the process (here
    the test itself, with its engines), so VmHWM, which starts afresh, is read where there is one."""
    try:
        return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM")) / 1024
    except (OSError, StopIteration):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


if a.child:
    import gc
    # what both loads share (libraries, the tokenizer, the autoencoder, the first run of every kernel) is paid before the
    # measurement starts, by the same load and stream on the tiny model
    w = TransferStream(a.warm, a.taehv, TransferConfig(**BASE), device="cpu", dtype=torch.bfloat16, low_ram=a.child == "low_ram")
    w.set_prompt(PROMPT); w.generate_latent(torch.randn(48, 1, 4, 8)); del w
    gc.collect(); before = rss_mb()
    # a precision other than the files': the weights must be converted, as on the T4 (bfloat16 files, float16 model),
    # so the normal load cannot leave them memory-mapped
    e = TransferStream(a.model, a.taehv, TransferConfig(**BASE), device="cpu", dtype=torch.bfloat16, low_ram=a.child == "low_ram")
    loaded = rss_mb(); e.set_prompt(PROMPT)
    g = torch.Generator().manual_seed(0); z = e.generate_latent(torch.randn(48, 1, 4, 8, generator=g))
    print(json.dumps({"before_mb": round(before, 1), "after_load_mb": round(loaded, 1), "after_prompt_and_latent_mb": round(rss_mb(), 1),
                      "checksum": float(z.double().sum())})); sys.exit(0)

from diffusers import Cosmos3OmniTransformer


def build(hidden: int, inter: int, layers: int, shard: str | None = None) -> Path:
    d = Path(tempfile.mkdtemp(prefix="tinynano_")); src = Path(a.tokenizer_from)
    shutil.copytree(src / "text_tokenizer", d / "text_tokenizer"); (d / "vae").mkdir(); shutil.copy(src / "vae" / "config.json", d / "vae" / "config.json")
    torch.manual_seed(0)
    tr = Cosmos3OmniTransformer(hidden_size=hidden, head_dim=16, num_attention_heads=hidden // 16, num_key_value_heads=hidden // 32,
                                intermediate_size=inter, num_hidden_layers=layers, vocab_size=151936, hidden_act="silu", qk_norm_for_text=True,
                                use_und_k_norm_for_gen=False, rope_axes_dim=[2, 2, 2], rope_theta=5e6, rms_norm_eps=1e-6, action_gen=False)
    with torch.no_grad():
        for n, p in tr.named_parameters():
            p.copy_(1.0 + 0.2 * torch.randn_like(p) if (p.ndim == 1 and "norm" in n) else torch.randn_like(p) * (0.6 / max(p.shape[-1], 1) ** 0.5 if p.ndim > 1 else 0.1))
    tr.save_pretrained(d / "transformer", **({"max_shard_size": shard} if shard else {}))
    return d


res, tmp = {}, []
one = build(64, 96, 3); tmp.append(one)
many = Path(tempfile.mkdtemp(prefix="tinynano_")); tmp.append(many)       # the same weights in several shards, as Nano ships
shutil.copytree(one / "text_tokenizer", many / "text_tokenizer"); shutil.copytree(one / "vae", many / "vae")
Cosmos3OmniTransformer.from_pretrained(one / "transformer").save_pretrained(many / "transformer", max_shard_size="15MB")
res["shards"] = len(list((many / "transformer").glob("*.safetensors")))


def stream(e, n=7):
    """Latents, then frames through the autoencoder; the prompt changes after latent 3. -> everything worth comparing."""
    e.reset(); e.set_prompt(PROMPT)
    out = {"text_k": torch.stack(e._text[0]), "text_v": torch.stack(e._text[1])}
    g = torch.Generator().manual_seed(0); shape = (48, 1, 4, 8); zs = []
    for t in range(n):
        if t == 3:
            e.set_prompt(PROMPT2)
        c = torch.randn(shape, generator=g); noises = [torch.randn(shape, generator=g) for _ in range(4)]
        zs.append(e.generate_latent(c, noises=noises))
    out["latents"] = torch.stack(zs)
    out["hist_k"] = torch.stack([torch.stack(k) for k in e.hist.k]); out["hist_v"] = torch.stack([torch.stack(v) for v in e.hist.v])
    e.reset(); e.set_prompt(PROMPT)
    f1, _ = e.step(None, control=torch.rand(1, 3, 64, 128, generator=g)); f2, _ = e.step(None, control=torch.rand(4, 3, 64, 128, generator=g))
    out["frames"] = torch.cat([f1, f2])
    return out


def equal(x, y):
    return all(x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and torch.equal(x[k], y[k]) for k in x) and set(x) == set(y)


# 1. TransferStream, normal against low_ram
ref = None
for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
    normal = TransferStream(str(one), a.taehv, TransferConfig(**BASE), device="cpu", dtype=dt)
    low = TransferStream(str(many), a.taehv, TransferConfig(**BASE), device="cpu", dtype=dt, low_ram=True)
    rn, rl = stream(normal), stream(low)
    res[f"transfer_{name}_identical"] = equal(rn, rl)
    res[f"transfer_{name}_latent_dtype"] = [str(rn["latents"].dtype), str(rl["latents"].dtype), str(rn["text_k"].dtype), str(rl["text_k"].dtype)]
    res[f"transfer_{name}_param_dtypes_match"] = all(
        p.dtype == low.tr.get_parameter(n).dtype for n, p in normal.tr.named_parameters() if low.tr.get_parameter(n).device.type != "meta")
    res[f"transfer_{name}_finite"] = bool(torch.isfinite(rl["latents"]).all() and torch.isfinite(rl["frames"]).all())
    if name == "fp32":
        ref, eng_n, eng_l = rn, normal, low
res["time_embedder_fp32_in_bf16"] = str(low.tr.time_embedder.linear_1.weight.dtype) == "torch.float32" == str(normal.tr.time_embedder.linear_1.weight.dtype)

# 2. the plain engine with guidance: two text-tower runs per prompt
scfg = dict(width=128, height=64, steps=2, window=2, sink=1, guidance=2.0)
outs = []
for kw in ({}, {"low_ram": True}):
    e = CosmosStream(str(many), a.taehv, StreamConfig(**scfg), device="cpu", dtype=torch.float32, **kw)
    e.set_prompt(PROMPT, "blurry"); g = torch.Generator().manual_seed(3)
    fr = [e.step(torch.rand(1 if i == 0 else 4, 3, 64, 128, generator=g))[0] for i in range(4)]
    outs.append((torch.cat(fr), torch.stack(e._text_neg[0])))
res["plain_engine_guidance_identical"] = bool(torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]))

# 3. what is resident
tr = eng_l.tr
is_text = lambda n: any(n in ns for ns in eng_l._names["text_layers"]) or n in eng_l._names["embed"]
nbytes = lambda names: sum(tr.get_parameter(n).numel() * tr.get_parameter(n).element_size() for n in names)
res["text_tower_resident_after_prompt"] = sum(tr.get_parameter(n).device.type != "meta" for n, _ in tr.named_parameters() if is_text(n))
res["gen_tower_resident"] = all(tr.get_parameter(n).device.type == "cpu" for n in eng_l._names["gen"] + eng_l._names["rest"])
res["resident_bytes"] = eng_l.resident(); res["gen_plus_rest_bytes"] = nbytes(eng_l._names["gen"] + eng_l._names["rest"])
res["normal_resident_bytes"] = eng_n.resident()
res["names_cover_model"] = sorted(eng_l._names["gen"] + eng_l._names["rest"] + eng_l._names["embed"] + sum(eng_l._names["text_layers"], [])) == sorted(
    n for n, _ in tr.named_parameters())
res["rest"] = eng_l._names["rest"]
peak, orig_stream = [], eng_l._stream


def counting(names):
    orig_stream(names)
    peak.append(sum(any(tr.get_parameter(n).device.type != "meta" for n in ns) for ns in eng_l._names["text_layers"]))


eng_l._stream = counting; eng_l.set_prompt(PROMPT); eng_l._stream = orig_stream
res["text_layers_resident_at_once_max"] = max(peak); res["text_layer_loads_per_prompt"] = len(peak)

# 4. a text layer does not fit: the generation tower steps aside and is read back
calls = {"n": 0, "gen_away_during_text": None}


def tight(names):
    calls["n"] += 1
    if calls["n"] == 2:                    # the second text layer of the first attempt
        raise torch.OutOfMemoryError("injected")
    if calls["n"] == 3:
        calls["gen_away_during_text"] = all(tr.get_parameter(n).device.type == "meta" for n in eng_l._names["gen"])
    orig_stream(names)


eng_l._stream = tight; r4 = stream(eng_l, n=3); eng_l._stream = orig_stream
ref3 = stream(eng_n, n=3)
res["fallback_identical"] = equal(ref3, r4); res["fallback_gen_was_freed"] = calls["gen_away_during_text"]
res["fallback_gen_back"] = eng_l.resident() == res["resident_bytes"]
eng_l._gen_changed = True
try:
    eng_l._place("gen", "meta"); res["changed_tower_refuses_to_leave"] = False
except RuntimeError:
    res["changed_tower_refuses_to_leave"] = eng_l.resident() == res["resident_bytes"]
eng_l._gen_changed = False

# 5. peak resident memory of a fresh process (a bigger model: the tiny one disappears in the interpreter's own memory)
big = build(256, 768, 4, shard="100MB"); tmp.append(big)
ckpt_mb = sum(f.stat().st_size for f in (big / "transformer").glob("*.safetensors")) / 2**20
rss = {}
for mode in ("normal", "low_ram"):
    o = subprocess.run([sys.executable, __file__, "--tokenizer-from", a.tokenizer_from, "--taehv", a.taehv, "--child", mode, "--model", str(big), "--warm", str(one)],
                       capture_output=True, text=True)
    if o.returncode:
        print(o.stderr[-3000:]); sys.exit(1)
    rss[mode] = json.loads(o.stdout.strip().splitlines()[-1])
grow = lambda m: round(rss[m]["after_prompt_and_latent_mb"] - rss[m]["before_mb"], 1)
res["rss"] = {"checkpoint_mb": round(ckpt_mb, 1), "shards": len(list((big / "transformer").glob("*.safetensors"))), "normal": rss["normal"],
              "low_ram": rss["low_ram"], "normal_growth_mb": grow("normal"), "low_ram_growth_mb": grow("low_ram")}
res["rss_same_output"] = rss["normal"]["checksum"] == rss["low_ram"]["checksum"]
for d in tmp:
    shutil.rmtree(d, ignore_errors=True)

res["pass"] = bool(
    res["shards"] > 1 and res["transfer_fp32_identical"] and res["transfer_bf16_identical"] and res["transfer_fp32_finite"] and res["transfer_bf16_finite"]
    and res["transfer_fp32_param_dtypes_match"] and res["transfer_bf16_param_dtypes_match"] and res["time_embedder_fp32_in_bf16"]
    and res["plain_engine_guidance_identical"] and res["text_tower_resident_after_prompt"] == 0 and res["gen_tower_resident"]
    and res["resident_bytes"] == {"cpu": res["gen_plus_rest_bytes"]} and res["names_cover_model"]
    and res["text_layers_resident_at_once_max"] == 1 and res["text_layer_loads_per_prompt"] == 3
    and res["fallback_identical"] and res["fallback_gen_was_freed"] and res["fallback_gen_back"] and res["changed_tower_refuses_to_leave"]
    and res["rss_same_output"] and res["rss"]["low_ram_growth_mb"] < 0.5 * res["rss"]["checkpoint_mb"]
    and res["rss"]["low_ram_growth_mb"] < res["rss"]["normal_growth_mb"])
print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
