# Round two: measured numbers

Colab T4, half precision, 25 Dec 2026, unless a file says otherwise. File names say what was run; "v2" is the second
student (the one in `weights/edge_student.safetensors`), files without it belong to the first student.

* `student_speed_*`, `eval_webcam_*`, `eval_heldout_*`: `bench/stream_bench.py` (fps, flicker ratio, follow).
* `val_*`: `train/val.py`, latent error against the teacher on the held-out clip.
* `warp_*`: `bench/consistency.py`, warp error along the input's optical flow. It rewards blur: read it next to the clips.
* `sd_*`: `bench/sd_bench.py`. `*_first_depth` used a depth render over the camera's full range (nearly black) and is kept as the negative result.
* `teacher_ab_*`: teacher settings compared before training.
* `tensorrt_*`: `bench/trt_attempt.py`.
* `low_vram_edge_t4.json`: one tower on the GPU at a time; same output, 2.85 GB instead of 5.99 GB after the prompt.
* `equiv_nano_shape_small_model.json`: the restructured forward against the reference on a small random model of Nano's shape (CPU).
* `server_*`: `bench/ws_client.py` against the real server.
