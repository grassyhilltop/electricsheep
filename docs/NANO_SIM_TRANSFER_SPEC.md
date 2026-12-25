# Cosmos3-Nano-Sim-Transfer: streaming engine spec

Read-only code study, 2026-12-25. Nothing was run on a GPU and no weights were downloaded.

| Tag | Root | Revision |
| --- | --- | --- |
| `CF/` | `/tmp/claude-0/s/221753949980/scratchpad/nano_study/cosmos-framework/cosmos_framework` | NVIDIA/cosmos-framework `b52271d` |
| `CO/` | `/tmp/claude-0/s/221753949980/scratchpad/nano_study/cosmos/skills/cosmos3-inference-simulation-transfer` | nvidia/cosmos `262af45` |
| `HF/` | `/tmp/claude-0/s/221753949980/scratchpad/nano_study/hf` | `nvidia/Cosmos3-Nano-Sim-Transfer@main` (`/` in file names became `_`) |
| `DF/` | `/tmp/claude-0/s/221753949980/scratchpad/ext/diffusers/src/diffusers` | huggingface/diffusers `e4de371` |

Short names: `ar_video.py` = `CF/inference/pipelines/interactive/ar_video.py`; `ar_generation.py`, `ar_layout.py`, `ar_inputs.py` are in `CF/trainer/pipelines/interactive/`; `attention.py`, `kv_cache.py` in `CF/model/mot/causal/`; `transfer.py`, `transfer_streaming.py`, `transfer_preprocessing.py` in `CF/inference/`; `prompts.py`, `control_chunks.py`, `control_requests.py`, `control_media.py` in `CF/inference/preprocessing/`; `model-contract.md`, `inference-contract.md`, `transfer-guide.md` in `CO/references/`.

Code quotes are condensed (wrapped statements joined, arguments elided); each number is the line where the statement starts. "Derived" marks my arithmetic.

## A. Model shape

`HF/transformer_config.json` (class `Cosmos3OmniTransformer`) against Cosmos3-Edge:

| Key | Nano-Sim-Transfer | Edge |
| --- | --- | --- |
| hidden_size / layers | 4096 / 36 | 2048 / 28 |
| heads / KV heads / head_dim | 32 / 8 / 128 | 16 / 8 / 128 |
| MLP | `silu` gated (gate, up, down), 12288 | `relu2` (up, down), 9216 |
| qk_norm_for_text / use_und_k_norm_for_gen | true / false | false / true |
| rope_theta, axes | 5e6, [24, 20, 20], interleaved | 1e8, [24, 20, 20] |
| rms_norm_eps | 1e-6 | 1e-5 |
| patch / latent channels / patch dim | 2 / 48 / 192 | same |
| timestep_scale, margin, base_fps | 0.001, 15000, 24 | same |
| vocab | 151936 (Qwen2 tokenizer) | 131072 |
| action_gen / sound_gen | false / false | true / false |

Extra keys (`video_temporal_causal: true`, `joint_attn_implementation: "three_way"`, a metadata block `cosmos3_nano_sim_bimanual`) add no parameters. The weight index holds exactly the 804 tensors of diffusers' class (`DF/models/transformers/transformer_cosmos3.py:409-510`): 22 per layer plus `embed_tokens`, `lm_head`, `norm`, `norm_moe_gen`, `proj_in`, `proj_out`, `time_embedder`. There is no control embedding, modality embedding or extra projection (`HF/transformer_diffusion_pytorch_model.safetensors.index.json`; `enable_vision_modality_embeddings: false`, `enable_media_modality_embedding: false` in `HF/config.json`).

Parameters, derived from `HF/cosmos3_nano_sim_bimanual_expected_diffusers_weights.json` (all BF16):

| Part | Parameters |
| --- | --- |
| Total | 15,156,222,144 |
| Generation tower (gen layers, `proj_in/out`, `time_embedder`, `norm_moe_gen`) | 6,965,486,784 |
| Text tower (und layers, `embed_tokens`, `norm`, `lm_head`) | 8,190,735,360; `lm_head` (622,329,856) is unused |

Files: transformer, 6 shards, 30,312,534,432 bytes; `vae/diffusion_pytorch_model.safetensors`, 1,409,400,600 bytes (`AutoencoderKLWan`, Wan 2.2, z=48, 16x spatial, 4x temporal). `HF/checkpoint.json`: `"source_weights": "ema"`.

## B. Token layout per latent step

Each latent `t` takes six generation-tower passes over one frame of tokens (390 at 832x480): one control pass, four denoise passes, one clean replay. Text runs once, with the first control. `ar_video.py`:

```python
1022  include_text = transfer_history_cache_idx == 0
1023  control_latent = vision_items[0][:, :, chunk_start:chunk_end]
1026  host._seed_frame_into_kv_cache(
1027      frame_latent=control_latent,
1028      frame_idx=transfer_history_cache_idx,
1029      position_frame_idx=chunk_start, ...
1056      condition_frame_indexes_vision=list(range(chunk_len)),
1137  include_text_in_pack = chunk_start == 0 and not is_transfer   # the target pack never carries text
```

- Same VAE for controls: `_encode_item(pipeline, item, "Control items", ...)` (`ar_inputs.py:202-205`); streaming: `yield model.encode(pixels)` (`transfer_streaming.py:383`).
- Control tokens are clean conditioning frames: `proj_in` only, no timestep embedding, no modality embedding. `ar_generation.py:193-197` passes `timestep_val = 0.0`, but conditioned frames never enter the timestep list (`CF/data/sequence_packing/common/temporal_causal.py:283`, `if frame_t not in condition_set_vision:`), and the network embeds timesteps for noisy rows only (`CF/model/mot/network.py:1111-1118`; `packed_tokens = vae2llm(packed_patches)` at 1294). The clean RGB replay is treated the same way.
- Noisy target tokens: `proj_in(x) + time_embedder(σ)`; `σ·1000·0.001 = σ` (`network.py:1114`).
- Positions: control `t` and target `t` get identical (time, row, col), since both packs use frame index `t`. `CF/data/sequence_packing/interactive/packers.py`:

```python
285  frame_stride: int | float = base_fps / _fps
305  text_offset_for_pack = cached_text_offset + unified_3d_mrope_temporal_modality_margin
311  ... text_offset_for_pack + seed_frames * frame_stride
```

  `time = L + 15000 + t·24/fps`, rows and columns from 0, `L = len(chat tokens) + 2` (`CF/data/sequence_packing/common/modality.py:276-300`); text sits at `0..L-1` on all axes. This is the Edge engine's `_positions`. Training packs `[text][controls][targets]` and rewinds the clock between the two items (`CF/data/sequence_packing/generator/packers.py:575-579`).

## C. Attention in causal mode

Inference has no mask tensor. Each pass is full attention from the current frame's queries over `cat([text, history, current])`, `is_causal=False` (`attention.py:2081-2103`). Visibility is whatever the cache holds when the pass runs:

| Pass | Keys visible |
| --- | --- |
| Control `C_t` | text; `C_j` and clean `R_j` for kept `j < t`; itself |
| Target `R_t`, noisy, 4 steps | text; the same history; `C_t`; itself |
| Replay `R_t`, clean | same as the target pass |

Training used the same field (`attention.py:1221-1348`): controls causal (1145) plus clean RGB of strictly earlier frames (`if policy.controls_read_strict_past_clean_rgb:`, 1286-1299); targets see earlier clean RGB and themselves (609-703) plus controls through `t` (1334). `ar_video.py:556-568` refuses any other policy. The text tower is causal and never sees video.

## D. KV cache

- Entries are interleaved `C_0, R_0, C_1, R_1, …` (`ar_video.py:1060, 1311`); text K/V are stored once, separately.
- Denoise passes do not write: `"write_gen_cache": False` (`ar_generation.py:744`). Only the control pass and a replay of the final clean `x0` do (`ar_video.py:1242-1311`; the last frame of a finite clip is skipped, 1244). Without the replay later frames "attend through a perturbed v_N and collapse to noise" (1229-1233).
- Window `W = kv_cache_inference_size` and sink `S = attention_sink_size` count latent frames, one control and one RGB entry each (`ar_video.py`):

```python
778  gen_cache_size = 2 * transfer_sliding_window_size
779  physical_attention_sink_size = 2 * host.pipeline.config.attention_sink_size
926  recent_past_frames = transfer_sliding_window_size - attention_sink_size - 1
929  transfer_history_control_max_tokens = 2 * recent_past_frames * transfer_tokens_per_frame
931  transfer_history_target_max_tokens = (2 * recent_past_frames + 1) * transfer_tokens_per_frame
```

  History = first `S` pairs (pinned) + last `W-S-1` pairs, plus `C_t` for target and replay (`kv_cache.py:2796-2822`). `W = None` keeps everything and needs `S = 0`. Shipped: 51 / 1 (`HF/config.json`). Documented runs: 0 / 0 for 121 frames, 30 / 3 for 600; with `W-S-1 = 0` "the output can wash out", and without a sink brightness can drift (`inference-contract.md:70-86`).
- The temporal index keeps growing. Keys are cached already rotated at the absolute frame index (`_pad_packed_tokens_by_sample(k_gen_, ...)`, `CF/model/mot/unified_mot.py:1004-1005`); "Eviction must not reset the temporal position clock" (`model-contract.md:73`).
- Derived size: 390 x 36 layers x 8 heads x 128 x (K+V) x 2 bytes = 57.5 MB per entry; 3.5 GB at W=30, 5.9 GB at W=51. Keys per target pass at saturation: `L + (2W-1)·390`.

## E. Sampler

`ar_generation.py:330-404`; `t_list = [1.0, 0.9375, 0.8333333333333334, 0.625]`, 0 appended (`ar_layout.py:274-278`):

```python
353  x = initial_noise.float()
363  timestep = torch.full((x.shape[0], 1), sigma_cur * max_timestep, ...)   # max_timestep = 1000 (line 352)
369  velocity = velocity_fn(x, timestep).float()
371  x0_pred = x - sigma_cur_tensor * velocity
372  if sigma_next == 0.0: x = x0_pred
398  step_seed = int(seed) + int(frame_idx) * 1_000_003 + (int(step_idx) + 1) * 9_176
400  noise = torch.empty_like(x).normal_(generator=generator)
401  x = (1.0 - sigma_next_tensor) * x0_pred + sigma_next_tensor * noise
```

- x0-prediction and re-noise with fresh noise every step (`sample_type: "sde"`), not Euler. `HF/scheduler_scheduler_config.json` agrees (`"stochastic_sampling": true`, `"shift": 1.0`), and diffusers' step is the same formula (`DF/schedulers/scheduling_flow_match_euler_discrete.py:515-518`).
- Flow: `x_σ = (1-σ)·x0 + σ·ε`, so the model predicts `v = ε - x0`.
- Each latent starts from pure noise, seed `seed + t` (`ar_video.py:1118-1123`). No shift is applied; the list "is already shifted" (`model-contract.md:89-90`).
- Guidance is forced to 1: `guidance = 1.0 if sampler_mode == "distilled"` (`transfer.py:634-635`).
- Fewer steps: `full_t_list[:distilled_num_steps] + [0.0]` (`ar_layout.py:279-283`), so 2 steps = `[1.0, 0.9375, 0]`. Quality: not determined.

## F. Prompt

1. Caption, formatted from the request with `num_frames` = total frames, `fps = int(round(fps))`, `autoregressive = False` (`control_chunks.py:200-205`):
   - JSON object without a top-level `description` (the published sample): inject `"duration": f"{int(num_frames / fps)}s"`, `"fps": float(fps)`, `"resolution": {"H": h, "W": w}`, `aspect_ratio`, then `json.dumps(prompt_obj)` (`prompts.py:125-144`).
   - Plain text: `CAPTION_META_SEPARATOR = "\n\nMeta: "` (`prompts.py:19`) followed by the two templates of `CO/assets/sample_args.json:18-19`.
2. Chat template with the Transfer system prompt, `add_generation_prompt=True` (`CF/data/reasoner/processors/qwen3_vl.py:10-13, 44-58`; `ar_video.py:1657`).
3. The packer appends `<|im_end|>` (eos, 151645) and `<|vision_start|>` (151652); no BOS (`CF/data/sequence_packing/common/sequence.py:262-265`).

832x480, 30 fps, 121 frames, with my example caption `A robot arm picks up a red cube.`:

```text
<|im_start|>system
You are a helpful assistant that generates images or videos following the user's instructions and control signals (edge maps, blur, depth, or segmentation).<|im_end|>
<|im_start|>user
A robot arm picks up a red cube.

Meta: The video is 4.0 seconds long and is of 30 FPS. This video is of 480x832 resolution.<|im_end|>
<|im_start|>assistant
<|im_end|><|vision_start|>
```

For the published sample the JSON form ends `…, "resolution": {"H": 480, "W": 832}, "aspect_ratio": "16,9", "duration": "4s", "fps": 30.0}` (keys already present keep their place; new ones are appended in the order duration, fps, resolution, aspect_ratio). Training used JSON 93% of the time and the dense `temporal_caption` 7% (`model-contract.md:93-95`). An optional emphasis sentence exists (`control_requests.py:198-205`): off in `sample_args.json:14`, on in the export manifest (`emphasize_control_in_prompt: true`, `HF/transformer_config.json`).

## G. Controls

Every control is 3-channel video in `[0, 255]` at the model canvas, normalized `x / 127.5 - 1` (`control_media.py:62-64`), then VAE-encoded.

| Control | Preparation | Source |
| --- | --- | --- |
| Edge | `cv2.Canny(img, 100, 200)` on the resized uint8 RGB frame (3-channel input), white on black, repeated to 3 channels | `CF/datasets/generator/augmentors/transfer_control_input/control_input.py:99, 115, 118` |
| Blur, "medium" | area-downscale x2; bilateral filter (d 30, sigmaColor 150, sigmaSpace 100, each scaled by longest side / 720); linear upscale; cubic down to 1/10 and back | same file 153-161, 215-250; `blur.py:23-25, 43, 130-137` beside it |
| Depth | precomputed grayscale video; float32 bilinear antialiased resize, fractions kept | `transfer_preprocessing.py:112-117` |
| Seg | precomputed color-coded mask video; nearest resize | `transfer_preprocessing.py:109-111` |

Resize RGB first, then compute edge or blur (`transfer-guide.md:63-66`). RGB resize is bicubic antialiased, full frame, no crop, at most 3% aspect distortion. 480-tier canvases: 640x640, 736x544, 544x736, 832x480, 480x832.

Depth polarity is not in the code. Training read `depth_pervideo_video_depth_anything` and `segmentation_sam2_color_video_v2` (`CF/datasets/generator/transfer_augmentors.py:113, 119`). I decoded frame 0 of the two published depth samples: R=G=B, near is bright, far and empty background are 0. Exact normalization: not determined. Seg palette of the precomputed videos: not determined (the augmentor assigns arbitrary colors per instance on black, `seg.py:55-86` in the same directory as `control_input.py`).

Streaming: latent 0 covers pixel frame 0; latent `k >= 1` covers frames `1+4(k-1) … 4k` (`transfer_streaming.py:296-306`). The causal encoder keeps state: "The first call must contain one frame; later calls must contain `4 * N` frames" (`CF/model/tokenizer/visual/wan_vae/adapters.py:188-189`). Decoding is per latent with a cached decoder, clamped to `[-1, 1]` (`transfer.py:613, 637`).

## H. Traps

1. No RGB input. The target starts from noise; a real prefix is refused (`transfer.py:507`). The camera or 3D render must become the control, not an img2img start.
2. The control pass attends to generated RGB history, so control K/V cannot be computed ahead of generation.
3. Clean passes add no timestep embedding; embedding `σ = 0` is wrong.
4. Caching K/V from a denoise step (the engine's `last_step`) is off-distribution.
5. Positions stay absolute, stride `24/fps`, using the control stream's real fps.
6. BF16 weights and cache (`kv_cache_dtype: null`), sampler arithmetic in float32. The release already holds EMA weights.
7. Trained at the 480 tier, on clips of at most 51 latents (`transfer_streaming.py:37`).
8. Derived cost: 6 passes x 390 tokens through a 6.97 B tower per 4 frames. Edge's generation tower is 1.41 B, so each token-pass costs about 4.9x.
9. Derived memory: the text tower (about 15 GB) is needed only when the prompt changes; steady state is the 13.9 GB generation tower plus the cache.

## I. Published speed

`HF/README.md:294-302`, vLLM-Omni, one GPU, 480p, frames/s:

| GB200 | H100 | H200 | H20 | RTX Pro 6000 |
| --- | --- | --- | --- | --- |
| 24.5 | 14.6 | 14.9 | 4 | 8.3 |

Also "up to eight parallel environments on a single GB200" (line 86). Derived: H100 = 3.65 latents/s = 274 ms per latent, at most about 46 ms per pass.

## Minimal engine plan

1. Load with the existing `Cosmos3OmniTransformer.from_pretrained`; keep `lm_head = None`.
2. `_tokenize`: add the system message and format the caption as in F; keep `eos + <|vision_start|>`.
3. `_run_text_tower`: unchanged. Optionally move the text layers off the GPU afterwards.
4. `_positions`: unchanged; pass the absolute latent index, the same slot for `C_t` and `R_t`.
5. Replace camera img2img with a control path: resize, build edge/depth/blur/seg, encode (1 frame, then 4), patchify.
6. `_gen_impl`: unchanged. Per latent:
   - control: `x = C_t`, `n_clean = N`, `want_kv=True`, `want_out=False`, context = text + history;
   - denoise x4: `x` = noise, `n_clean = 0`, `sigmas=[1, 15/16, 5/6, 5/8]`, `sampler="renoise"`, context = text + history + `C_t`;
   - replay: `x = x0`, `n_clean = N`, `want_kv=True`, `want_out=False`, same context.
7. `_push_history`: append `C_t` then `R_t`, both tagged with slot `t`; evict in pairs, keeping the first `S` and the last `W-S-1` (engine `sink = S`, `window = W-S-1`).
8. `_context`: text, sink pairs, recent pairs, and `C_t` for target and replay, rotated with the stored slots (slots repeat).
9. Fix `cache="replay"`, `reindex=False`, `guidance=1`; disable strength, feedback, R-CFG and motion-noise, which assume an RGB start latent.

## Open questions

1. Depth normalization and range; segmentation palette.
2. Whether TAEHV-encoded control latents are close enough to Wan 2.2 VAE latents.
3. Which duration to state in the prompt for an endless stream.
4. Whether the emphasis sentence should be on.
5. Meaning of `conditioning.no_eviction: true` in the manifest.
6. Quality with fewer than 4 steps, with small windows, below the 480 tier, or in fp16.
7. How vLLM-Omni reaches the published numbers (`clean_commit_mode: framewise`, `overlap_vae_decode`, CUDA graphs); its code is not in these repositories.
8. Bit-exact noise: the framework draws on the GPU generator, in BF16 for the initial noise.
