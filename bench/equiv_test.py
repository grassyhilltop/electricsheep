"""Check CosmosStream's restructured forward pass against the reference Cosmos3OmniTransformer.forward.

Same weights, same inputs: text + three latent frames in one sequence. The reference runs both towers jointly;
CosmosStream runs the text tower once, caches its keys/values, then runs only the generation tower.
Case A: all frames noisy. Case B: frame 0 clean (image-to-video conditioning). They must agree to rounding error."""
import json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig

dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[sys.argv[1] if len(sys.argv) > 1 else "fp32"]
# ES_MODEL / ES_TAEHV / ES_SIZE / ES_DEVICE point the test at another checkpoint of the same class (e.g. a Nano-shaped one)
_w, _h = (int(v) for v in os.environ.get("ES_SIZE", "448x256").split("x"))
eng = CosmosStream(os.environ.get("ES_MODEL", "/content/models/Cosmos3-Edge"), os.environ.get("ES_TAEHV", "/content/models/taehv"),
                   StreamConfig(width=_w, height=_h), dtype=dtype, device=os.environ.get("ES_DEVICE"))
tr, dev = eng.tr, eng.device
ids = eng._tokenize("A dog walks on the grass, watercolor painting")
L, T = ids.shape[0], 3
gh, gw = eng.grid; n = gh * gw
g = torch.Generator().manual_seed(0)
lat = torch.randn(1, eng.zc, T, gh * eng.p, gw * eng.p, generator=g).to(dev)
t = 700.0
pos_vis = eng._positions(list(range(T)), L)
pos = torch.cat([torch.arange(L, dtype=torch.float32, device=dev).unsqueeze(0).expand(3, -1), pos_vis], 1)
text = eng._run_text_tower(ids)
ref_cos, ref_sin = tr.rotary_emb(position_ids=pos.unsqueeze(1), device=dev, dtype=torch.float32)
eng_dtype, eng.dtype = eng.dtype, torch.float32
my_cos, my_sin = eng._rope(pos); eng.dtype = eng_dtype
rope_err = max((ref_cos.squeeze(0) - my_cos.squeeze(1)).abs().max().item(), (ref_sin.squeeze(0) - my_sin.squeeze(1)).abs().max().item())
res = {"dtype": str(dtype), "text_tokens": L, "vision_tokens": T * n, "rope_max_abs_diff": rope_err}
for case, clean_frames in (("all_noisy", 0), ("frame0_clean", 1)):
    noisy = torch.arange(clean_frames, T, device=dev)
    idx = torch.arange(L + clean_frames * n, L + T * n, device=dev)
    with torch.no_grad():
        ref = tr(input_ids=ids, text_indexes=torch.arange(L, device=dev), position_ids=pos, und_len=L, sequence_length=L + T * n,
                 vision_tokens=[lat.to(dtype)], vision_token_shapes=[(T, gh, gw)],
                 vision_sequence_indexes=torch.arange(L, L + T * n, device=dev), vision_mse_loss_indexes=idx,
                 vision_timesteps=torch.full((idx.numel(),), t, device=dev), vision_noisy_frame_indexes=[noisy],
                 return_dict=False)[0][0][0].float()                                   # [C, T, h, w], clean frames zero
        mine, _ = eng._gen_forward(eng._patchify(lat[0]), clean_frames * n, t / 1000.0, pos_vis, text[0], text[1])
    mine = eng._unpatchify(torch.cat([torch.zeros(clean_frames * n, mine.shape[1], device=dev), mine], 0))
    a, b = ref[:, clean_frames:], mine[:, clean_frames:]
    res[case] = {"max_abs_diff": (a - b).abs().max().item(), "ref_abs_mean": a.abs().mean().item(),
                 "rel_err": ((a - b).norm() / a.norm()).item(), "cosine": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()}
print(json.dumps(res, indent=1))
_out = Path(os.environ.get("ES_OUT", "/content/out")); _out.mkdir(parents=True, exist_ok=True)
(_out / f"equiv_{sys.argv[1] if len(sys.argv) > 1 else 'fp32'}.json").write_text(json.dumps(res, indent=1))
