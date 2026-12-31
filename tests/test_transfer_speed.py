"""The speed options of the Nano-Sim-Transfer engine, on the small random model the parity test builds (CPU, fp32).

Each option is run over a stream that fills the window and evicts history, with the same control latents and the same
noise as the plain engine, and compared with it: the generated latents and, after flush(), the cached history.
Merged forwards, padding and folded attention must agree with the plain passes to rounding error. It also checks the
number of forwards per latent, the step schedules, the canvases, that padding gives one context length per kind of
forward, a prompt change in the middle of a merged stream, and the MLX twin on the options it mirrors.
It cannot say anything about speed on a GPU or about picture quality.

    python tests/test_transfer_speed.py --tokenizer-from <dir with Nano's text_tokenizer/ and vae/config.json> --taehv <taehv dir> [--compile] [--no-mlx]
"""
import argparse, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer-from", required=True); ap.add_argument("--taehv", required=True)
ap.add_argument("--compile", action="store_true", help="also run one merged, padded stream through torch.compile (slow on CPU)")
ap.add_argument("--no-mlx", action="store_true")
a = ap.parse_args()
from diffusers import Cosmos3OmniTransformer
from cosmos_stream.engine import Timings
from cosmos_stream.transfer_engine import TransferStream, TransferConfig, schedule, SIGMAS

model_dir = Path(tempfile.mkdtemp(prefix="tinynano_")); src = Path(a.tokenizer_from)
shutil.copytree(src / "text_tokenizer", model_dir / "text_tokenizer"); (model_dir / "vae").mkdir(); shutil.copy(src / "vae" / "config.json", model_dir / "vae" / "config.json")
torch.manual_seed(0)
tr = Cosmos3OmniTransformer(hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, intermediate_size=96, num_hidden_layers=3,
                            vocab_size=151936, hidden_act="silu", qk_norm_for_text=True, use_und_k_norm_for_gen=False, rope_axes_dim=[2, 2, 2],
                            rope_theta=5e6, rms_norm_eps=1e-6, action_gen=False)
with torch.no_grad():
    for n, p in tr.named_parameters():
        p.copy_(1.0 + 0.2 * torch.randn_like(p) if (p.ndim == 1 and "norm" in n) else torch.randn_like(p) * (0.6 / max(p.shape[-1], 1) ** 0.5 if p.ndim > 1 else 0.1))
tr.save_pretrained(model_dir / "transformer")

BASE = dict(width=128, height=64, fps=30, steps=4, window=3, sink=1, control="given")
PROMPT = "A wooden room with a red ball on a table."
eng = TransferStream(str(model_dir), a.taehv, TransferConfig(**BASE), device="cpu", dtype=torch.float32)
T = 8
rel = lambda x, y: float((x.double() - y.double()).norm() / x.double().norm().clamp(min=1e-12))


def run(over: dict, n: int = T, seed: int = 0, prompt_change_at: int | None = None, plain_from: int | None = None):
    """A stream of n latents. Returns (latents, history after flush, forwards per latent, token-passes, context sizes)."""
    eng.cfg = TransferConfig(**{**BASE, **over}); eng.reset(); eng.set_prompt(PROMPT)
    shape = (48, 1, eng.cfg.height // 16, eng.cfg.width // 16)
    g = torch.Generator().manual_seed(seed)
    zs, fw, tp, ctx = [], [], [], []
    for t in range(n):
        if t == prompt_change_at:
            eng.set_prompt("A stone hall with a blue cube on the floor.")
        if t == plain_from:             # every speed option switched off in the middle of the stream, without a reset
            eng.cfg = TransferConfig(**BASE)
        c = torch.randn(shape, generator=g); noises = [torch.randn(shape, generator=g) for _ in range(4)]
        zs.append(eng.generate_latent(c, noises=noises))
        fw.append(eng.last["forwards"]); tp.append(eng.last["token_passes"]); ctx.append((eng.last["context_keys"], eng.last["context_slots"]))
    if hasattr(eng, "flush"):
        eng.flush()
    hist = (list(eng.hist.index), [torch.stack(k) for k in eng.hist.k], [torch.stack(v) for v in eng.hist.v])
    return zs, hist, fw, tp, ctx


def same(ref, got):
    """Worst relative error of the latents and of the cached history; None if the history has other entries."""
    if ref[1][0] != got[1][0]:
        return None
    errs = [rel(x, y) for x, y in zip(ref[0], got[0])]
    errs += [rel(x, y) for x, y in zip(ref[1][1], got[1][1])] + [rel(x, y) for x, y in zip(ref[1][2], got[1][2])]
    return max(errs) if errs else 0.0


res, ok = {}, True
TOL = 1e-4
L = None

# ---- 1. each option against the plain engine, over several window shapes (eviction, sinks only, no history at all)
windows = {"w3_s1": dict(window=3, sink=1), "w6_s2": dict(window=6, sink=2), "w4_s0": dict(window=4, sink=0),
           "w2_s1_sinks_only": dict(window=2, sink=1), "w1_s0_no_history": dict(window=1, sink=0)}
eng.set_prompt(PROMPT); L = eng._text[2]
options = {
    "merge_control": dict(merge_control=True),
    "merge_replay": dict(merge_replay=True),
    "merge_both": dict(merge_control=True, merge_replay=True),
    "merge_both_one_mask": dict(merge_control=True, merge_replay=True, merge_attention="mask"),
    "pad_context": dict(pad_context=True),
    "pad_text": dict(pad_text=L + 17),
    "attn_fold": dict(attn_fold=True),
    "all_blocks": dict(merge_control=True, merge_replay=True, pad_context=True, pad_text=L + 17, attn_fold=True),
    "all_one_mask": dict(merge_control=True, merge_replay=True, pad_context=True, pad_text=L + 17, attn_fold=True, merge_attention="mask"),
}
res["equivalence_max_rel_err"] = {}
refs = {}
for wn, w in windows.items():
    refs[wn] = run(w)
    row = {}
    for on, o in options.items():
        e = same(refs[wn], run({**w, **o}))
        row[on] = None if e is None else float(f"{e:.2e}")
        ok &= e is not None and e < TOL
    res["equivalence_max_rel_err"][wn] = row
# the comparison can fail: a merged forward WITHOUT the block separation (every token sees every token) must differ
import types
plain_impl = eng._blocks_impl
def leaky(self, x, pos, t_embed, sizes, cuts, ctx_k, ctx_v, vis, want_kv, want_out, one_mask, fold):
    out, kv = plain_impl(x, pos, t_embed, (sum(sizes),), (max(cuts),), ctx_k, ctx_v, vis, want_kv, want_out, one_mask, fold)
    if out is not None and len(sizes) > 1:
        out = out[-sizes[-1]:]
    return out, kv
eng._blocks_impl = types.MethodType(leaky, eng)
e = same(refs["w3_s1"], run({**windows["w3_s1"], "merge_control": True, "merge_replay": True}))
eng._blocks_impl = plain_impl
res["without_block_separation_rel_err"] = None if e is None else float(f"{e:.2e}")
ok &= e is None or e > 100 * TOL

# ---- 2. forwards and token-passes per latent in steady state (4 steps)
res["forwards_per_latent"] = {}
want_fw = {"plain": 6, "merge_control": 5, "merge_replay": 5, "merge_both": 4}
for on, o in [("plain", {}), ("merge_control", options["merge_control"]), ("merge_replay", options["merge_replay"]), ("merge_both", options["merge_both"])]:
    _, _, fw, tp, _ = run(o)
    res["forwards_per_latent"][on] = {"forwards": fw[-1], "token_passes": tp[-1]}
    ok &= fw[-1] == want_fw[on] and tp[-1] == 6
# a window with no recent pairs: the replay is dead once the pinned pair is in, with and without the skip the same output
r_skip, r_noskip = run(dict(window=2, sink=1)), run(dict(window=2, sink=1, skip_dead_replay=False))
res["dead_replay"] = {"forwards_with_skip": r_skip[2][-1], "forwards_without": r_noskip[2][-1], "rel_err": same(r_noskip, r_skip)}
ok &= r_skip[2][-1] == 5 and r_noskip[2][-1] == 6 and res["dead_replay"]["rel_err"] == 0.0
r = run(dict(window=2, sink=1, merge_control=True, merge_replay=True))
res["dead_replay"]["forwards_merged"] = r[2][-1]; ok &= r[2][-1] == 4 and r[3][-1] == 5

# ---- 3. step schedules: truncation as in NVIDIA's code, and hand-picked levels
res["schedules"] = {str(n): [round(s, 4) for s in schedule(TransferConfig(steps=n))] for n in (1, 2, 3, 4)}
ok &= all(schedule(TransferConfig(steps=n)) == SIGMAS[:n] for n in (1, 2, 3, 4))
res["forwards_by_steps"] = {}
for n in (1, 2, 3):
    r0, r1 = run(dict(steps=n)), run(dict(steps=n, merge_control=True, merge_replay=True))
    res["forwards_by_steps"][str(n)] = {"plain": r0[2][-1], "merged": r1[2][-1], "rel_err": float(f"{same(r0, r1):.2e}")}
    ok &= r0[2][-1] == n + 2 and r1[2][-1] == n and same(r0, r1) < TOL
ok &= same(run(dict(steps=2)), run(dict(sigmas=[1.0, 15 / 16]))) == 0.0
r0, r1 = run(dict(sigmas=[1.0, 0.625])), run(dict(sigmas=[1.0, 0.625], merge_control=True, merge_replay=True))
res["sigmas_1_0.625"] = {"forwards": [r0[2][-1], r1[2][-1]], "rel_err": float(f"{same(r0, r1):.2e}"),
                         "differs_from_truncation": same(run(dict(steps=2)), r0) > 1e-3}
ok &= r0[2][-1] == 4 and r1[2][-1] == 2 and same(r0, r1) < TOL and res["sigmas_1_0.625"]["differs_from_truncation"]
bad = 0
for s in ([0.9, 0.5], [1.0, 1.0], [1.0, 0.0]):
    try:
        schedule(TransferConfig(sigmas=s))
    except ValueError:
        bad += 1
res["bad_sigmas_refused"] = bad; ok &= bad == 3

# ---- 4. canvases: tokens per latent, and a stream on another canvas
tok = {}
for w, h in ((832, 480), (640, 352), (448, 256)):
    eng.cfg = TransferConfig(width=w, height=h); tok[f"{w}x{h}"] = eng.tokens_per_frame
res["tokens_per_latent"] = tok; ok &= tok == {"832x480": 390, "640x352": 220, "448x256": 112}
r0, r1 = run(dict(width=96, height=96), n=5), run(dict(width=96, height=96, merge_control=True, merge_replay=True, pad_context=True), n=5)
res["other_canvas_rel_err"] = float(f"{same(r0, r1):.2e}"); ok &= same(r0, r1) < TOL and eng.tokens_per_frame == 9

# ---- 5. padding: one context length per kind of forward from the first latent on
def shapes(over):
    seen, impl = set(), eng._blocks_impl
    def spy(self, x, pos, t_embed, sizes, cuts, ctx_k, ctx_v, vis, *rest):
        seen.add((len(sizes), int(ctx_k[0].shape[1]), vis is not None, t_embed is not None)); return impl(x, pos, t_embed, sizes, cuts, ctx_k, ctx_v, vis, *rest)
    eng._blocks_impl = types.MethodType(spy, eng)
    try:
        r = run(over)
    finally:
        eng._blocks_impl = impl
    return seen, r
full = dict(merge_control=True, merge_replay=True, pad_text=L + 17)
s_pad, r_pad = shapes({**full, "pad_context": True}); s_nopad, _ = shapes({**full})
res["distinct_forward_shapes"] = {"padded": len(s_pad), "not_padded": len(s_nopad), "context_lengths_padded": sorted({m for _, m, _, _ in s_pad})}
N = 8
ok &= len({m for nb, m, _, _ in s_pad if nb == 1}) == 1 and len({m for nb, m, _, _ in s_pad if nb == 3}) == 1 and len(s_pad) < len(s_nopad)
res["context_keys_real_then_slots"] = [list(c) for c in r_pad[4]]       # real keys grow while the window fills; slots do not
ok &= len({c[1] for c in r_pad[4]}) == 1 and r_pad[4][0][0] < r_pad[4][-1][0] and r_pad[4][-1][0] == L + (2 * 2 + 1) * N
# a prompt longer than the pad is left unpadded and still right
e = same(refs["w3_s1"], run(dict(pad_text=3, pad_context=True))); ok &= e is not None and e < TOL

# ---- 6. a prompt change in the middle of a merged stream: the held frame is replayed under the old prompt first
e = same(run({}, prompt_change_at=4), run(dict(merge_control=True, merge_replay=True, pad_context=True), prompt_change_at=4))
res["prompt_change_rel_err"] = float(f"{e:.2e}"); ok &= e < TOL
# ---- 6b. the speed options switched off mid-stream: the latent merge_replay was holding is replayed first, so the
# history has no hole and the rest of the stream is the plain engine's
e = same(run({}), run(dict(merge_control=True, merge_replay=True), plain_from=4))
res["options_off_midstream_rel_err"] = None if e is None else float(f"{e:.2e}"); ok &= e is not None and e < TOL

# ---- 7. frames in, frames out, with everything on
def frames(over):
    eng.cfg = TransferConfig(**{**BASE, **over}); eng.reset(); eng.set_prompt(PROMPT)
    g = torch.Generator().manual_seed(3); outs, passes = [], []
    for i in range(6):
        o, tm = eng.step(None, control=torch.rand(1 if i == 0 else 4, 3, 64, 128, generator=g)); outs.append(o); passes.append(tm.passes)
    return torch.cat(outs), passes
f0, p0 = frames({}); f1, p1 = frames(options["all_blocks"])
res["end_to_end"] = {"frames": [int(f0.shape[0]), int(f1.shape[0])], "max_abs_diff": float(f"{(f0 - f1).abs().max():.2e}"), "passes": [p0[-1], p1[-1]]}
ok &= f0.shape[0] == f1.shape[0] == 21 and (f0 - f1).abs().max() < 1e-3 and p0[-1] == 6 and p1[-1] == 4

# ---- 8. torch.compile over the merged, padded forwards (CPU: no CUDA graphs; this only shows that it compiles and agrees)
if a.compile:
    eng.compile(mode="default")
    try:
        e = same(refs["w3_s1"], run(options["all_blocks"]))
        res["compiled_rel_err"] = float(f"{e:.2e}"); ok &= e < 1e-3
    finally:
        eng._compiled, eng._compiled_blocks = None, None

# ---- 9. the MLX twin mirrors the schedule options and the dead-replay skip
if not a.no_mlx:
    from cosmos_stream.mlx_transfer import TransferStreamMLX
    me = TransferStreamMLX(str(model_dir), a.taehv, TransferConfig(**BASE), dtype="fp32", compile=False, low_mem=True)
    res["mlx_vs_torch_rel_err"] = {}
    for name, over in [("steps_2", dict(steps=2)), ("steps_1", dict(steps=1)), ("sigmas_1_0.625", dict(sigmas=[1.0, 0.625])),
                       ("sinks_only_window", dict(window=2, sink=1))]:
        eng.cfg = TransferConfig(**{**BASE, **over}); eng.reset(); eng.set_prompt(PROMPT)
        me.cfg = TransferConfig(**{**BASE, **over}); me.reset(); me.set_prompt(PROMPT)
        rng = np.random.default_rng(1); errs = []; passes = None
        for t in range(5):
            c = rng.standard_normal((48, 1, 4, 8), dtype=np.float32); noises = [rng.standard_normal((48, 1, 4, 8), dtype=np.float32) for _ in range(4)]
            tm = Timings()
            zt = eng.generate_latent(torch.from_numpy(c), noises=[torch.from_numpy(x) for x in noises])
            zm = me.generate_latent(c, tm, noises=noises)
            errs.append(float(np.linalg.norm(zt.numpy() - zm) / np.linalg.norm(zt.numpy()))); passes = (eng.last["forwards"], tm.passes)
        res["mlx_vs_torch_rel_err"][name] = {"rel_err": float(f"{max(errs):.2e}"), "forwards_torch_mlx": list(passes)}
        ok &= max(errs) < 2e-4 and passes[0] == passes[1] and list(eng.hist.index) == list(me.hist.index)

res["pass"] = bool(ok)
print(json.dumps(res, indent=1)); sys.exit(0 if ok else 1)
