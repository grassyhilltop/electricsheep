"""Which latent space does TAEHV (taew2_2) use: the Wan 2.2 VAE's raw latents, or the normalized ones the
diffusion model sees? Encode one clip with both autoencoders and compare. Also times both decoders."""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.engine import CosmosStream, StreamConfig
from cosmos_stream.video_io import read_video, write_video

video, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
cfg = StreamConfig(width=448, height=256)
eng = CosmosStream("/content/models/Cosmos3-Edge", "/content/models/taehv", cfg, full_vae=True)
src = read_video(video, cfg.width, cfg.height, max_frames=33).to(eng.device)
x = (src * 2 - 1).permute(1, 0, 2, 3).unsqueeze(0)                       # [1, 3, T, H, W]
with torch.no_grad():
    t = time.time(); raw = eng.vae.encode(x.float()).latent_dist.mode(); torch.cuda.synchronize(); vae_enc = time.time() - t
    norm = (raw - eng.lat_mean.view(1, -1, 1, 1, 1)) / eng.lat_std.view(1, -1, 1, 1, 1)
    padded = torch.cat([src[:1].expand(3, -1, -1, -1), src], 0)          # Wan alignment: the first latent is one frame
    t = time.time(); tz = eng.tae.encode_video(padded.unsqueeze(0).to(eng.tae_dtype), parallel=True, show_progress_bar=False).float()
    torch.cuda.synchronize(); tae_enc = time.time() - t
    tz = tz.permute(0, 2, 1, 3, 4)                                        # [1, C, T, h, w]
    r = {"vae_latent_shape": list(raw.shape), "tae_latent_shape": list(tz.shape),
         "mse_tae_vs_raw": (tz - raw).pow(2).mean().item(), "mse_tae_vs_normalized": (tz - norm).pow(2).mean().item(),
         "std_raw": raw.std().item(), "std_norm": norm.std().item(), "std_tae": tz.std().item()}
    for label, z in (("raw", raw), ("normalized", norm)):
        t = time.time(); d = eng.tae.decode_video(z.permute(0, 2, 1, 3, 4).to(eng.tae_dtype), parallel=True, show_progress_bar=False)
        torch.cuda.synchronize(); r[f"tae_decode_s_{label}"] = round(time.time() - t, 3)
        d = d[0].float(); n = min(d.shape[0], src.shape[0])
        r[f"tae_decode_psnr_{label}"] = round((-10 * torch.log10((d[:n] - src[:n]).pow(2).mean())).item(), 2)
        write_video(str(out / f"tae_decode_{label}.mp4"), d.cpu(), 16)
    t = time.time(); d = eng.vae.decode(raw).sample; torch.cuda.synchronize(); r["vae_decode_s"] = round(time.time() - t, 3)
    d = ((d[0].permute(1, 0, 2, 3) + 1) / 2).clamp(0, 1); n = min(d.shape[0], src.shape[0])
    r["vae_decode_psnr"] = round((-10 * torch.log10((d[:n] - src[:n]).pow(2).mean())).item(), 2)
    r["vae_encode_s"], r["tae_encode_s"], r["frames"] = round(vae_enc, 3), round(tae_enc, 3), int(src.shape[0])
print(json.dumps(r, indent=1)); (out / "tae_check.json").write_text(json.dumps(r, indent=1))
