"""A headless stand-in for the studio page: streams a clip to a running server over its WebSocket and measures what
comes back. It exercises the same path a browser does (JPEG frames in, acknowledgements, JPEG frames out), so it
catches server and engine errors without a browser or a camera.

    python -m cosmos_stream.server --engine sd --port 8790 &
    python bench/ws_client.py --url ws://127.0.0.1:8790/ws --video clip.mp4 [--depth-video depth.mp4] --out out.mp4

With --depth-video each frame is sent as colour | depth side by side, as the studio's 3D-scene source does.
--mod '{"strength":0.5,"prompt_b":"a forest","mix":0.5}' sends one live modulation message after the reset.
--preview asks for the control image (the depth map) with every pass and counts how many arrive.
"""
import argparse, asyncio, io, json, struct, sys, time
from pathlib import Path
import aiohttp, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.video_io import read_video, write_video

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="ws://127.0.0.1:8790/ws"); ap.add_argument("--video", required=True)
ap.add_argument("--depth-video", default=None); ap.add_argument("--out", default=None); ap.add_argument("--frames", type=int, default=61)
ap.add_argument("--style", default=None); ap.add_argument("--config", default="{}", help="JSON of settings to send, as the page's controls would")
ap.add_argument("--inflight", type=int, default=8, help="frames sent ahead of the server's answers"); ap.add_argument("--token", default="")
ap.add_argument("--mod", default=None, help='JSON of one "mod" message, sent once after the reset')
ap.add_argument("--preview", action="store_true", help='set config "preview":"control" and count the control images that come back')
args = ap.parse_args()


def jpeg(t):
    buf = io.BytesIO(); Image.fromarray((t.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()).save(buf, "JPEG", quality=85); return buf.getvalue()


async def main():
    async with aiohttp.ClientSession() as s, s.ws_connect(args.url, max_msg_size=0) as ws:
        await ws.send_json({"type": "hello", "token": args.token})
        hello = json.loads((await ws.receive()).data)
        if hello.get("type") != "hello":
            raise SystemExit(f"server said: {hello}")
        info = hello["info"]; w, h = info["config"]["width"], info["config"]["height"]
        src = read_video(args.video, w, h, max_frames=args.frames)
        dep = read_video(args.depth_video, w, h, max_frames=args.frames) if args.depth_video else None
        cfg = {"type": "config", **json.loads(args.config), **({"style": args.style} if args.style else {}), "sbs": dep is not None,
               **({"preview": "control"} if args.preview else {})}
        await ws.send_json(cfg); await ws.send_json({"type": "reset"})
        if args.mod:
            await ws.send_json({"type": "mod", **json.loads(args.mod)})
        controls, control_size, order_ok, pending_control = 0, None, True, False
        outs, errors, sent, got, t0 = [], [], 0, 0, time.time()
        first = None
        while got < src.shape[0] - 4 and time.time() - t0 < 600:
            while sent < src.shape[0] and sent - got < args.inflight:
                f = src[sent] if dep is None else torch.cat([src[sent], dep[sent]], -1)
                await ws.send_bytes(struct.pack("<d", time.time() * 1000) + jpeg(f)); sent += 1
            try:
                msg = await ws.receive(timeout=120)
            except asyncio.TimeoutError:
                errors.append("timeout waiting for the server"); break
            if msg.type == aiohttp.WSMsgType.TEXT:
                m = json.loads(msg.data)
                if m.get("type") == "error":
                    errors.append(m.get("message")); break
            elif msg.type == aiohttp.WSMsgType.BINARY:
                (n,) = struct.unpack("<I", msg.data[:4]); head = json.loads(msg.data[4:4 + n])
                img = Image.open(io.BytesIO(msg.data[4 + n:])).convert("RGB")
                if head.get("kind") == "control":      # the preview: not an output frame
                    controls += 1; control_size = [img.width, img.height]; pending_control = True
                    continue
                if args.preview and head.get("i", 0) == 0:      # each pass's control image must come before its frames
                    order_ok &= pending_control; pending_control = False
                outs.append(torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(img.height, img.width, 3).permute(2, 0, 1).float() / 255)
                got += 1; first = first or time.time(); last_head = head
            else:
                errors.append(f"socket closed: {msg.type}"); break
        dt = time.time() - (first or t0)
        r = {"engine": info.get("engine"), "size": [w, h], "frames_sent": sent, "frames_back": got,
             "fps_end_to_end": round((got - 1) / dt, 2) if got > 1 else 0, "errors": errors, "last_header": last_head if got else None,
             "last_mean_rgb": [round(v, 3) for v in outs[-1].mean((1, 2)).tolist()] if outs else None}
        if args.preview:
            r |= {"controls": controls, "control_size": control_size, "control_before_frames": order_ok}
        print(json.dumps(r))
        if args.out and outs:
            write_video(args.out, torch.stack(outs), 24)

asyncio.run(main())
