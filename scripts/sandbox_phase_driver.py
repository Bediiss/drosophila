"""Gate 0: drive a running sandbox server through the four measured phases, then dump the
server telemetry (data/runs/sandbox_telemetry/server_*.json). Open the page with ?perf=1 at
the same time and press "Dump telemetry" (or P) to save the client side too.

  (a) calm 15 s  (b) 4 spider attacks  (c) 4 bird swoops  (d) slow-lunge attacks, which make
  GF spikes (auto bullet-time) likely

Usage: uv run --group world python scripts/sandbox_phase_driver.py [--port 8765]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time


async def run(port: int) -> None:
    from websockets.asyncio.client import connect

    async with connect(f"ws://127.0.0.1:{port}/ws", max_size=2**23) as ws:
        await ws.recv()

        async def pump(seconds: float):
            end = time.time() + seconds
            m = None
            while time.time() < end:
                with contextlib.suppress(TimeoutError):
                    m = json.loads(await asyncio.wait_for(ws.recv(), 0.1))
            return m

        async def cmd(**kw):
            await ws.send(json.dumps(kw))

        await cmd(cmd="live")
        await cmd(cmd="speed", value=1.0)
        await cmd(cmd="tod", value=0.4)
        await cmd(cmd="telemetry", reset=True)
        await pump(0.5)
        print("(a) calm 15 s", flush=True)
        await pump(15)
        print("(b) spider attacks", flush=True)
        for _ in range(4):
            await cmd(cmd="attack")
            await pump(4)
        print("(c) bird swoops", flush=True)
        for _ in range(4):
            await cmd(cmd="swoop")
            await pump(5)
        print("(d) slow lunges (GF spikes -> auto bullet-time)", flush=True)
        await cmd(cmd="lunge_rv", value=70)
        for _ in range(6):
            await cmd(cmd="attack")
            m = await pump(5)
        await cmd(cmd="lunge_rv", value=30)
        await cmd(cmd="telemetry")
        m = await pump(1.0)
        print("GF spikes so far:", m["stats"]["gf_spikes"] if m else "?", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    asyncio.run(run(ap.parse_args().port))


if __name__ == "__main__":
    main()
