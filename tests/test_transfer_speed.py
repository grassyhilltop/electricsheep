"""The speed options of the Nano-Sim-Transfer engine, on the small random model the parity test builds (CPU, fp32).

Each option is run over a stream that fills the window and evicts history, with the same control latents and the same
noise as the plain engine, and compared with it: the generated latents and, after flush(), the cached history.
Merged forwards, padding and folded attention must agree with the plain passes to rounding error. It also checks the
number of forwards per latent, the step schedules, the canvases, that padding gives one context length per kind of
forward, a prompt change in the middle of a merged stream, and the MLX twin on the options it mirrors.
Sections 10 to 15 cover the second round, whose options change the picture (thinned and pooled history, dropped
history controls, regenerating only the changed tokens, the output upscale, torchao quantisation): there the checks are
which entries and tokens are used, the key counts, that merged, padded and separate passes still agree with each
other, and the identities that hold exactly (a weighted pooled key is n copies of the key; a pass over part of a frame
given the true keys of the rest is the pass over the whole frame).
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
    refused = 0                                   # the second-round options are not in the MLX twin: it says so
    for over in (dict(hist_pool=2), dict(hist_stride=2), dict(hist_control_keep=1), dict(reuse_static=True), dict(out_width=256, out_height=128)):
        me.cfg = TransferConfig(**{**BASE, **over}); me.reset(); me.set_prompt(PROMPT)
        try:
            me.generate_latent(np.zeros((48, 1, 4, 8), np.float32))
        except NotImplementedError:
            refused += 1
    res["mlx_refuses_second_round_options"] = refused; ok &= refused == 5


# =====================================================================================================================
# Second round: options that change the picture. On a random model nothing can be said about the picture; these check
# that each option does what its description says, that the identities that must hold do hold, and the arithmetic.
finite = lambda r: all(bool(torch.isfinite(z).all()) for z in r[0])
W6 = dict(window=6, sink=1)
ref6 = run(W6, n=10)
N8 = 8                                                   # tokens per latent at 128x64

# ---- 10. hist_stride: which latents stay, and merged = separate
res["hist_stride"] = {}
r = run({**W6, "hist_stride": 2}, n=10)
res["hist_stride"]["slots_kept_stride2_window6"] = sorted(set(r[1][0])); ok &= sorted(set(r[1][0])) == [0, 4, 6, 8, 9]      # pinned 0, the newest, and three even ones: reaches 5 back, not 3
r3 = run({**W6, "hist_stride": 3}, n=11)
res["hist_stride"]["slots_kept_stride3_window6"] = sorted(set(r3[1][0])); ok &= sorted(set(r3[1][0])) == [0, 3, 6, 9, 10]
res["hist_stride"]["slots_kept_plain_window6"] = sorted(set(ref6[1][0])); ok &= sorted(set(ref6[1][0])) == [0, 6, 7, 8, 9]
e = same(r, run({**W6, "hist_stride": 2, "merge_control": True, "merge_replay": True, "pad_context": True, "attn_fold": True}, n=10))
res["hist_stride"]["merged_vs_separate_rel_err"] = None if e is None else float(f"{e:.2e}"); ok &= e is not None and e < TOL
e = same(r, run({**W6, "hist_stride": 2, "merge_control": True, "merge_replay": True, "merge_attention": "mask"}, n=10))
ok &= e is not None and e < TOL
ok &= same(ref6, run({**W6, "hist_stride": 1, "attn_fold": True}, n=10)) < TOL and finite(r)
res["hist_stride"]["changes_the_output"] = rel(ref6[0][-1], r[0][-1]) > 1e-3; ok &= res["hist_stride"]["changes_the_output"]
res["hist_stride"]["context_keys_plain_vs_stride2_window4"] = [run(W6, n=10)[4][-1][0], run(dict(window=4, sink=1, hist_stride=2), n=10)[4][-1][0]]

# ---- 11. hist_pool: a pooled key with weight n is n copies of the key; pooling on an odd grid; key counts; consistency
res["hist_pool"] = {}
g0 = torch.Generator().manual_seed(5)
q_, k_, v_ = torch.randn(4, 5, 16, generator=g0), torch.randn(2, 7, 16, generator=g0), torch.randn(2, 7, 16, generator=g0)
dup = lambda a_: torch.cat([a_, a_[:, -1:].repeat(1, 3, 1)], 1)
bias = torch.zeros(1, 7); bias[0, -1] = float(np.log(4.0))
errs = [rel(eng._attend_masked(q_, dup(k_), dup(v_), None, f), eng._attend_masked(q_, k_, v_, bias, f)) for f in (False, True)]
res["hist_pool"]["weighted_key_equals_copies_rel_err"] = float(f"{max(errs):.2e}"); ok &= max(errs) < 1e-5
ok &= rel(eng._attend_masked(q_, dup(k_), dup(v_), None, False), eng._attend_masked(q_, k_, v_, None, False)) > 1e-3   # and the weight matters
# an odd grid (3x3 tokens at 96x96): 2x2 cells of 4, 2, 2 and 1 tokens
eng.cfg = TransferConfig(**{**BASE, "width": 96, "height": 96, "hist_pool": 2}); eng.reset(); eng.set_prompt(PROMPT)
kk = [torch.randn(2, 9, 16, generator=g0) for _ in range(3)]; kvp = [(k, k * 2) for k in kk]
eng._push_pair(kvp, kvp, 0)
_, pk, pv, rc, logw = eng._pool_entry(1)
want = torch.stack([kk[0][:, [0, 1, 3, 4]].mean(1), kk[0][:, [2, 5]].mean(1), kk[0][:, [6, 7]].mean(1), kk[0][:, 8]], 1)
res["hist_pool"]["odd_grid"] = {"pooled_tokens": int(pk[0].shape[1]), "counts": [int(round(float(x))) for x in logw.exp()],
                                "rows": rc[0].tolist(), "cols": rc[1].tolist(), "mean_rel_err": float(f"{rel(want, pk[0]):.1e}")}
ok &= res["hist_pool"]["odd_grid"] == {"pooled_tokens": 4, "counts": [4, 2, 2, 1], "rows": [0.5, 0.5, 2.0, 2.0], "cols": [0.5, 2.0, 0.5, 2.0],
                                       "mean_rel_err": res["hist_pool"]["odd_grid"]["mean_rel_err"]} and rel(want, pk[0]) < 1e-6 and rel(want * 2, pv[0]) < 1e-6
P2 = {**W6, "hist_pool": 2}
rp = run(P2, n=10)
# keys of a denoise pass at saturation: text + pinned pair + newest pair full + 3 older pairs pooled (2 tokens each) + C_t
res["hist_pool"]["context_keys"] = {"plain": ref6[4][-1][0] - L, "pooled": rp[4][-1][0] - L}
ok &= ref6[4][-1][0] - L == 11 * N8 and rp[4][-1][0] - L == 2 * N8 + 2 * N8 + 3 * 2 * 2 + N8
variants = {"merged": dict(merge_control=True, merge_replay=True), "merged_one_mask": dict(merge_control=True, merge_replay=True, merge_attention="mask"),
            "merged_padded_folded": dict(merge_control=True, merge_replay=True, pad_context=True, pad_text=L + 17, attn_fold=True),
            "padded": dict(pad_context=True), "no_bias_merged": None}
res["hist_pool"]["variants_vs_separate_rel_err"] = {}
for vn, o in variants.items():
    if o is None:
        e = same(run({**P2, "hist_pool_bias": False}, n=10), run({**P2, "hist_pool_bias": False, "merge_control": True, "merge_replay": True, "pad_context": True}, n=10))
    else:
        e = same(rp, run({**P2, **o}, n=10))
    res["hist_pool"]["variants_vs_separate_rel_err"][vn] = None if e is None else float(f"{e:.2e}"); ok &= e is not None and e < TOL
_, rpad = shapes({**P2, "merge_control": True, "merge_replay": True, "pad_context": True, "pad_text": L + 17})
res["hist_pool"]["padded_slots"] = sorted({c[1] for c in rpad[4]}); ok &= len({c[1] for c in rpad[4]}) == 1
e = same(ref6, run({**W6, "hist_pool": 2, "hist_pool_keep": 5}, n=10))        # nothing is old enough to pool: the plain engine
res["hist_pool"]["keep_all_rel_err"] = float(f"{e:.2e}"); ok &= e < TOL
res["hist_pool"]["changes_the_output"] = rel(ref6[0][-1], rp[0][-1]) > 1e-3
res["hist_pool"]["bias_changes_the_output"] = rel(rp[0][-1], run({**P2, "hist_pool_bias": False}, n=10)[0][-1]) > 1e-4
ok &= res["hist_pool"]["changes_the_output"] and res["hist_pool"]["bias_changes_the_output"] and finite(rp)

# ---- 12. hist_control_keep: older latents are seen through their RGB tokens only
res["hist_control_keep"] = {}
C1 = {**W6, "hist_control_keep": 1}
rc1 = run(C1, n=10)
res["hist_control_keep"]["context_keys"] = rc1[4][-1][0] - L; ok &= rc1[4][-1][0] - L == (1 + 2 + 3 + 1) * N8      # pinned RGB, newest pair, 3 RGB, C_t
e = same(rc1, run({**C1, "merge_control": True, "merge_replay": True, "pad_context": True, "attn_fold": True}, n=10))
res["hist_control_keep"]["merged_vs_separate_rel_err"] = None if e is None else float(f"{e:.2e}"); ok &= e is not None and e < TOL
ok &= same(ref6, run({**W6, "hist_control_keep": 99}, n=10)) < TOL and rel(ref6[0][-1], rc1[0][-1]) > 1e-3 and finite(rc1)
both = {**W6, "hist_pool": 2, "hist_control_keep": 1, "hist_stride": 2}
rb = run(both, n=10)
e = same(rb, run({**both, "merge_control": True, "merge_replay": True, "pad_context": True, "pad_text": L + 17, "attn_fold": True}, n=10))
res["hist_control_keep"]["all_three_merged_vs_separate_rel_err"] = None if e is None else float(f"{e:.2e}"); ok &= e is not None and e < TOL
res["hist_control_keep"]["all_three_context_keys"] = rb[4][-1][0] - L
bad = 0
for o in (dict(hist_pool=2, hist_pool_keep=0), dict(hist_control_keep=0), dict(hist_stride=0)):
    try:
        run({**W6, **o}, n=2)
    except ValueError:
        bad += 1
res["bad_history_options_refused"] = bad; ok &= bad == 3

# ---- 13. reuse_static: only the changed tokens are regenerated
RB = dict(width=192, height=128, fps=30, steps=2, window=4, sink=1, control="given")     # 4 x 6 = 24 tokens
NR, SH = 24, (48, 1, 8, 12)
def stream(over, ctrl, seed=0):
    eng.cfg = TransferConfig(**{**RB, **over}); eng.reset(); eng.set_prompt(PROMPT)
    g = torch.Generator().manual_seed(seed); zs, info = [], []
    for c in ctrl:
        zs.append(eng.generate_latent(c, noises=[torch.randn(SH, generator=g) for _ in range(4)])); info.append(dict(eng.last))
    return zs, (list(eng.hist.index), [torch.stack(k) for k in eng.hist.k], [torch.stack(v) for v in eng.hist.v]), info
gc = torch.Generator().manual_seed(11)
rnd = lambda: torch.randn(SH, generator=gc)
def touch(c, r, col):                                   # the same control with one token (2x2 latent cells) changed
    c = c.clone(); c[:, :, 2 * r:2 * r + 2, 2 * col:2 * col + 2] += 1.0; return c
tokmap = lambda z: eng._patchify(z)                     # [24, 192]
res["reuse_static"] = {}
ctrl_rand = [rnd() for _ in range(6)]
plain = stream({}, ctrl_rand)
e1 = same(plain, stream(dict(reuse_static=True), ctrl_rand))                               # everything changed: made in full
e2 = same(plain, stream(dict(reuse_static=True, reuse_max_fraction=1.0, reuse_refresh=99), ctrl_rand))   # ... through the partial path
e3 = same(plain, stream(dict(reuse_static=True, reuse_max_fraction=1.0, reuse_refresh=99, merge_control=True, attn_fold=True), ctrl_rand))
res["reuse_static"]["all_changed_vs_plain_rel_err"] = [float(f"{x:.2e}") for x in (e1, e2, e3)]; ok &= max(e1, e2, e3) < TOL
a_, b_ = rnd(), rnd()
# nothing changes from latent 2 on: no forward, the same latent, the same keys at a new slot
zs, hist, info = stream(dict(reuse_static=True, reuse_refresh=99), [a_, b_, b_, b_])
res["reuse_static"]["still"] = {"forwards": [i["forwards"] for i in info], "token_passes": [i["token_passes"] for i in info],
                                "same_latent": bool((zs[2] == zs[1]).all() and (zs[3] == zs[1]).all()), "slots": hist[0],
                                "same_keys": bool((hist[1][-1] == hist[1][-3]).all() and (hist[2][-2] == hist[2][-4]).all())}
ok &= res["reuse_static"]["still"] == {"forwards": [4, 4, 0, 0], "token_passes": [4.0, 4.0, 0.0, 0.0], "same_latent": True,
                                       "slots": [0, 0, 2, 2, 3, 3], "same_keys": True}
# one token changes: with no dilation 1 token runs, with dilation 1 its 3x3 neighbourhood
b2 = touch(b_, 1, 2)
for dil, want_m in ((0, 1), (1, 9)):
    zs, hist, info = stream(dict(reuse_static=True, reuse_refresh=99, reuse_dilate=dil), [a_, b_, b_, b2, b2])
    d = (tokmap(zs[3]) - tokmap(zs[2])).abs().amax(1)                  # per token: did the latent change?
    moved = sorted(int(i) for i in d.nonzero().flatten())
    kd = (hist[1][-1] - hist[1][-3]).abs().amax((0, 1, 3))             # RGB keys of slot 4 against slot 3: latent 4 changed nothing
    row = {"tokens_run": round(info[3]["changed_fraction"] * NR), "token_passes": info[3]["token_passes"], "forwards": info[3]["forwards"],
           "tokens_whose_latent_changed": len(moved), "next_latent_forwards": info[4]["forwards"], "context_keys": info[3]["context_keys"] - eng._text[2]}
    res["reuse_static"][f"one_token_dilate_{dil}"] = row
    exp_tokens = [1 * 6 + 2] if dil == 0 else [r_ * 6 + c_ for r_ in (0, 1, 2) for c_ in (1, 2, 3)]
    ok &= row["tokens_run"] == want_m and abs(row["token_passes"] - 4 * want_m / NR) < 1e-3 and row["forwards"] == 4 and moved == exp_tokens
    ok &= row["next_latent_forwards"] == 0 and float(kd.max()) == 0.0
    # the changed tokens see: history (slots 0, 1, 2 -> 3 pairs = 6 frames) + C_t (whole frame) + the reused RGB tokens
    ok &= row["context_keys"] == 6 * NR + NR + (NR - want_m)
# merged control, padding, pooled history: the same numbers as the separate passes
seq = [a_, b_, b_, b2, touch(b2, 3, 0), touch(b2, 3, 0), touch(b_, 0, 5)]
r0 = stream(dict(reuse_static=True, reuse_refresh=99), seq)
errs = {"merge_control": same(r0, stream(dict(reuse_static=True, reuse_refresh=99, merge_control=True), seq)),
        "merged_padded_folded_one_mask": same(r0, stream(dict(reuse_static=True, reuse_refresh=99, merge_control=True, pad_context=True, pad_text=L + 17,
                                                              attn_fold=True, merge_attention="mask"), seq)),
        "merge_replay_is_ignored": same(r0, stream(dict(reuse_static=True, reuse_refresh=99, merge_replay=True), seq))}
rp0 = stream(dict(reuse_static=True, reuse_refresh=99, hist_pool=2, hist_control_keep=1), seq)
errs["with_pooled_history_merged_padded"] = same(rp0, stream(dict(reuse_static=True, reuse_refresh=99, hist_pool=2, hist_control_keep=1, merge_control=True,
                                                                 pad_context=True), seq))
res["reuse_static"]["variants_vs_separate_rel_err"] = {k: None if v is None else float(f"{v:.2e}") for k, v in errs.items()}
ok &= all(v is not None and v < TOL for v in errs.values())
res["reuse_static"]["changed_fraction_over_the_stream"] = [i["changed_fraction"] for i in r0[2]]
# the periodic full latent, the too-much-changed fallback, a prompt change, the size buckets
_, _, info = stream(dict(reuse_static=True, reuse_refresh=3), [a_] + [b_] * 7)
res["reuse_static"]["full_latents_refresh_3"] = [i["full"] for i in info]; ok &= [i["full"] for i in info] == [True, True, False, False, True, False, False, True]
_, _, info = stream(dict(reuse_static=True, reuse_refresh=99, reuse_max_fraction=0.3, reuse_dilate=1), [a_, b_, b_, b2])
ok &= info[3]["full"] and info[3]["token_passes"] == 4.0                # 9 of 24 tokens is more than 0.3
# rolling refresh on a still control: a quarter of the frame per latent, every token within 4 latents, no full latent
zs, _, info = stream(dict(reuse_static=True, reuse_refresh=4, reuse_rolling=True, reuse_dilate=0), [a_] + [b_] * 9)
made = [sorted(int(i) for i in (tokmap(zs[j]) - tokmap(zs[j - 1])).abs().amax(1).nonzero().flatten()) for j in range(2, 10)]
res["reuse_static"]["rolling_refresh_4"] = {"token_passes": [i["token_passes"] for i in info], "full": [i["full"] for i in info][2:],
                                            "tokens_per_latent": [len(m_) for m_ in made], "all_tokens_within_4": sorted(sum(made[:4], [])) == list(range(NR)),
                                            "and_again": sorted(sum(made[4:8], [])) == list(range(NR))}
ok &= res["reuse_static"]["rolling_refresh_4"] == {"token_passes": [4.0, 4.0] + [1.0] * 8, "full": [False] * 8, "tokens_per_latent": [6] * 8,
                                                   "all_tokens_within_4": True, "and_again": True}
e = same(stream(dict(reuse_static=True, reuse_refresh=4, reuse_rolling=True), seq), stream(dict(reuse_static=True, reuse_refresh=4, reuse_rolling=True,
                                                                                               merge_control=True, pad_context=True, attn_fold=True), seq))
res["reuse_static"]["rolling_merged_vs_separate_rel_err"] = float(f"{e:.2e}"); ok &= e < TOL
eng.cfg = TransferConfig(**{**RB, "reuse_static": True, "reuse_refresh": 99}); eng.reset(); eng.set_prompt(PROMPT)
for i, c in enumerate([a_, b_, b_, b_]):
    if i == 3:
        eng.set_prompt("A stone hall with a blue cube on the floor.")
    eng.generate_latent(c)
res["reuse_static"]["full_after_prompt_change"] = eng.last["full"]; ok &= eng.last["full"]
_, _, info = stream(dict(reuse_static=True, reuse_refresh=99, reuse_dilate=0, reuse_bucket=0.25), [a_, b_, b_, b2])
res["reuse_static"]["bucket_quarter_frame_tokens_run"] = round(info[3]["changed_fraction"] * NR); ok &= round(info[3]["changed_fraction"] * NR) == 6
# the identity the partial passes rest on: a clean pass over some tokens of a frame, given the true keys and values of
# the others, gives exactly what the pass over the whole frame gives for those tokens
stream({}, ctrl_rand[:4]); eng.cfg = TransferConfig(**{**RB, "attn_fold": True})
t_ = eng.n_latents; pos_ = eng._positions([t_], L); c_ = tokmap(rnd()); hist_e = eng._hist_ents(t_)
ctx_ = eng._ctx(hist_e); _, kv_full = eng._blocks(c_, pos_, None, [NR], [ctx_[0][0].shape[1]], ctx_, True, False)
idx_ = torch.tensor([3, 8, 9, 20]); u_ = torch.tensor([i for i in range(NR) if i not in (3, 8, 9, 20)])
ext = ([k[:, u_] for k, _ in kv_full], [v[:, u_] for _, v in kv_full], pos_[:, u_], None)
ctx2 = eng._ctx(hist_e + [ext]); _, kv_part = eng._blocks(c_[idx_], pos_[:, idx_], None, [4], [ctx2[0][0].shape[1]], ctx2, True, False)
e = max(max(rel(kf[:, idx_], kp), rel(vf[:, idx_], vp)) for (kf, vf), (kp, vp) in zip(kv_full, kv_part))
res["reuse_static"]["partial_clean_pass_given_true_keys_rel_err"] = float(f"{e:.2e}"); ok &= e < TOL
ctx3 = eng._ctx(hist_e); _, kv_alone = eng._blocks(c_[idx_], pos_[:, idx_], None, [4], [ctx3[0][0].shape[1]], ctx3, True, False)
ok &= max(rel(kf[:, idx_], kp) for (kf, _), (kp, _) in zip(kv_full[1:], kv_alone[1:])) > 1e-3      # and without them it does not

# ---- 14. a bigger picture than the canvas
res["upscale"] = {}
for mode in ("bicubic", "bilinear", "latent"):
    eng.cfg = TransferConfig(**{**BASE, "out_width": 208, "out_height": 112, "upscale": mode, "upscale_sharpen": 0.3}); eng.reset(); eng.set_prompt(PROMPT)
    g = torch.Generator().manual_seed(3); shp = []
    for i in range(3):
        o, _ = eng.step(None, control=torch.rand(1 if i == 0 else 4, 3, 64, 128, generator=g)); shp.append(list(o.shape))
    res["upscale"][mode] = shp[-1]; ok &= shp == [[1, 3, 112, 208], [4, 3, 112, 208], [4, 3, 112, 208]] and bool(torch.isfinite(o).all()) and float(o.min()) >= 0 and float(o.max()) <= 1

# ---- 15. 8-bit weights through torchao: which layers, that it says so when it cannot, and that the wiring runs
res["quant"] = {}
eng.cfg = TransferConfig(**BASE)
res["quant"]["targets"] = {"mlp": len(eng.quant_targets("mlp")), "all": len(eng.quant_targets("all"))}
ok &= res["quant"]["targets"] == {"mlp": 9, "all": 21}       # 3 layers: gate, up, down; plus q, k, v, out
try:
    eng.quantize("fp8"); said = ""
except RuntimeError as ex:
    said = str(ex)
res["quant"]["fp8_on_cpu_says"] = said[:120]; ok &= ("FP8" in said or "torchao" in said) and eng.quant_applied == ""
import importlib.util
if importlib.util.find_spec("torchao") is None:
    res["quant"]["torchao"] = "not installed: int8wo not run"
    try:
        eng.quantize("int8wo"); ok = False
    except RuntimeError as ex:
        ok &= "torchao" in str(ex)
else:
    import warnings, logging
    warnings.simplefilter("ignore"); logging.disable(logging.WARNING)
    ref_q = run({}, n=4)
    w0 = eng.tr.layers[0].mlp_moe_gen.down_proj.weight.detach().clone() if hasattr(eng.tr.layers[0].mlp_moe_gen, "down_proj") else None
    eq = TransferStream(str(model_dir), a.taehv, TransferConfig(**{**BASE, "quant": "int8wo"}), device="cpu", dtype=torch.float32)
    keep, eng = eng, eq
    try:
        rq = run(dict(quant="int8wo"), n=4)
        e = max(rel(x, y) for x, y in zip(ref_q[0], rq[0]))
        kinds = sorted({type(m_.weight).__name__ for _, m_ in eq.quant_targets("mlp")})
        other = type(eq.tr.layers[0].self_attn.add_q_proj.weight).__name__
        res["quant"]["int8wo"] = {"applied": eq.quant_applied, "weight_types": kinds, "attention_weight_type": other, "latent_rel_err_vs_fp32": float(f"{e:.2e}")}
        ok &= eq.quant_applied == "int8wo" and kinds != ["Parameter"] and other == "Parameter" and 0 < e < 0.5
        try:
            eq.quantize("fp8wo"); ok = False
        except RuntimeError:
            pass
    finally:
        eng = keep
    logging.disable(logging.NOTSET)

res["pass"] = bool(ok)
print(json.dumps(res, indent=1)); sys.exit(0 if ok else 1)
