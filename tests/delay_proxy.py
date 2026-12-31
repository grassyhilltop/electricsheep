"""A TCP proxy that holds every byte back for a fixed time in each direction: a stand-in for a far-away tunnel.

    python tests/delay_proxy.py --listen 8771 --to 8770 --ms 120 [--jitter 0]

Everything a browser sends to 127.0.0.1:8771 reaches 127.0.0.1:8770 `ms` later, and the same on the way back, in
order. HTTP and WebSocket both pass (they are TCP on one port). A ping through it takes 2 * ms longer.
"""
import argparse
import asyncio
import random


async def pipe(reader, writer, ms, jitter):
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    async def out():
        while True:
            due, data = await q.get()
            wait = due - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            if data is None:
                break
            writer.write(data)
            await writer.drain()

    task = asyncio.create_task(out())
    last = 0.0
    try:
        while True:
            data = await reader.read(65536)
            due = max(last, loop.time() + (ms + random.uniform(0, jitter)) / 1000)   # never overtakes: TCP stays in order
            last = due
            q.put_nowait((due, data or None))
            if not data:
                break
        await task
    except (ConnectionError, asyncio.CancelledError):
        task.cancel()
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", type=int, required=True); ap.add_argument("--to", type=int, required=True)
    ap.add_argument("--ms", type=float, default=120.0, help="delay in each direction")
    ap.add_argument("--jitter", type=float, default=0.0, help="extra random delay, up to this many ms")
    a = ap.parse_args()

    async def client(r, w):
        try:
            r2, w2 = await asyncio.open_connection("127.0.0.1", a.to)
        except OSError:
            w.close(); return
        await asyncio.gather(pipe(r, w2, a.ms, a.jitter), pipe(r2, w, a.ms, a.jitter))

    srv = await asyncio.start_server(client, "127.0.0.1", a.listen)
    print(f"delay proxy: 127.0.0.1:{a.listen} -> 127.0.0.1:{a.to}, {a.ms:g} ms each way", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
