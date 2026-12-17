"""Gate 3: deterministic before/after screenshots of the sandbox in headless Chrome.

Starts its own server (fixed seed) and a headless Chrome with a throwaway profile, lets the
world run untouched at 5x (no commands that change the world, so the run is the same every
time), then for each shot pauses on a fixed DVR time, sets the camera and saves a PNG:

  1 day_follow     follow camera, the fly walking in the open around noon
  2 overview       the whole clearing from the overview camera, day
  3 night_glow     overview camera at night (bioluminescent caps)
  4 mid_strike     follow camera on the frame of a GF spike during a strike (bullet-time)

--gate4 adds the Showcase & fly-eye POV shots:
  6 pov_mid_strike      fly-eye POV, the spider lunging 7 ms before the GF spike (theta readout)
  7 pov_day             fly-eye POV, walking in the open
  8 showcase_strike     clean HUD (H), follow camera on the GF spike frame (replay)
  9 showcase_cascade    clean HUD, live: just after the first live GF launch, so the firing-
                        cascade badge shows the real spike delays from the event log
  10 pov_live_lunge     fly-eye POV, live at 0.1x: a spider attack (placed in front of the fly)
                        captured mid-lunge (the seeded strike at 21.9 s comes from behind-right,
                        outside the 140 deg POV)
  11 showcase_silenced  clean HUD, live: GF silenced, spider attacks until the fly is caught

The world is seeded and its tick sizes depend on its state only, so the same sim time shows
the same scene before and after a web/ change. --web serves another web/ folder (for example
main's, from a git worktree) with this checkout's server, so both sets come from one script.

Usage:
  uv run --group world python scripts/sandbox_shots.py --label before --web <main worktree>/web
  uv run --group world python scripts/sandbox_shots.py --label after
  uv run --group world python scripts/sandbox_shots.py --plan 120   # print a timeline to pick times
Output: data/runs/gate3_shots/<label>/<n>_<name>.png (not committed)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CDP_PORT = 9334
SEED = 0
# (file name, sim time in ms, camera); picked from a --plan run with seed 0
# (seed 0: the bird circles from 5 s; the spider lunges and the GF fires at 21947 ms; midnight
# is at about 54 s because nights run 6x faster)
SHOTS = [
    ("1_day_follow", 19_000.0, "follow"),
    ("2_overview", 19_500.0, "overview"),
    ("4_mid_strike", 21_960.0, "follow"),  # 13 ms after the GF spike, inside the 45 ms bullet-time
    ("3_night_glow", 54_000.0, "overview"),
]
EXTRA = [("5_dusk_follow", 47_000.0, "follow")]  # --dusk: golden low sun, for tuning only
GATE4 = [
    ("6_pov_mid_strike", 21_940.0, "pov"),
    ("7_pov_day", 19_000.0, "pov"),
    ("8_showcase_strike", 21_960.0, "follow", "showcase"),
]
_SHOWING = "document.body.classList.contains('showcase')"
CLEAN_HUD = f"{_SHOWING} || document.getElementById('b-show').click()"
FULL_HUD = f"{_SHOWING} && document.getElementById('b-show').click()"
_PT = "document.getElementById('pov-theta')"
POV_TXT = f"{_PT}.className + ' | ' + {_PT}.innerText"
BADGE_TXT = "document.getElementById('cascade').innerText"


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


# the normal launcher, with the static root swapped for --web
SERVE_WEB = (
    "import sys, pathlib; import drosophila.world.server as s; "
    "s.WEB = pathlib.Path(sys.argv[1]).resolve(); sys.argv = sys.argv[1:]; "
    "from drosophila.world.__main__ import main; main()"
)


def start_server(port: int, web: str | None) -> subprocess.Popen:
    if not port_free(port):
        sys.exit(f"port {port} is busy: stop the other server first")
    log = open(ROOT / "data" / "runs" / "gate3_shots_server.log", "w")  # noqa: SIM115
    launch = ["-c", SERVE_WEB, web] if web else ["-m", "drosophila.world"]
    proc = subprocess.Popen(
        [
            sys.executable,
            *launch,
            "--no-browser",
            "--port",
            str(port),
            "--seed",
            str(SEED),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=ROOT,
    )
    for _ in range(240):
        if not port_free(port):
            return proc
        if proc.poll() is not None:
            sys.exit("server exited; see data/runs/gate3_shots_server.log")
        time.sleep(0.5)
    proc.terminate()
    sys.exit("server did not start")


class Feed:
    """Our own WebSocket client: reads every frame (to know the sim time) and sends commands."""

    def __init__(self, ws):
        self.ws, self.last = ws, None

    async def pump(self):
        async for raw in self.ws:
            m = json.loads(raw)
            if m.get("type") == "frame":
                self.last = m

    async def send(self, **cmd):
        await self.ws.send(json.dumps(cmd))

    async def live_until(self, t_ms: float):
        while self.last is None or self.last["mode"] != "live" or self.last["t"] < t_ms:
            await asyncio.sleep(0.02)


async def plan(feed: Feed, seconds: float) -> None:
    await feed.send(cmd="speed", value=5)
    seen, t_next = set(), 0.0
    while True:
        await asyncio.sleep(0.02)
        f = feed.last
        if f is None or f["mode"] != "live":
            continue
        for g in f["gf_marks"]:
            if g not in seen:
                seen.add(g)
                print(
                    f"  GF spike at t={g:.1f} ms",
                    f"spider={f['spider']['mode']} bird={f['bird']['mode']}",
                )
        if f["t"] >= t_next:
            print(
                f"t={f['t'] / 1000:7.2f} s tod={f['tod']:.3f} fly={f['fly']['mode']:<9} "
                f"spider={f['spider']['mode']:<7} bird={f['bird']['mode']}"
            )
            t_next = f["t"] + 1000
        if f["t"] > seconds * 1000:
            return


async def shoot(feed: Feed, call, out: Path, shots: list) -> None:
    await feed.send(cmd="speed", value=5)
    for name, t, cam, *opt in sorted(shots, key=lambda s: s[1]):
        await feed.live_until(t + 1500)  # the DVR holds the last 20 s
        await feed.send(cmd="seek", t=t)  # pauses into replay at exactly t
        await asyncio.sleep(0.5)
        hud = CLEAN_HUD if "showcase" in opt else FULL_HUD
        await call(
            "Runtime.evaluate",
            expression=f"document.querySelector('.cam[data-v=\"{cam}\"]').click(); {hud}",
        )
        await asyncio.sleep(3.0)  # the strike framing eases in; let it settle
        f = feed.last
        r = await call("Page.captureScreenshot", format="png")
        path = out / f"{name}.png"
        path.write_bytes(base64.b64decode(r["result"]["data"]))
        print(
            f"{path.relative_to(ROOT)}  t={f['t']:.1f} ms tod={f['tod']:.3f} "
            f"spider={f['spider']['mode']} bird={f['bird']['mode']} fly={f['fly']['mode']}"
        )
        if cam == "pov":
            r = await call("Runtime.evaluate", expression=POV_TXT, returnByValue=True)
            print(f"   theta readout: {r['result']['result'].get('value')!a}")
        await feed.send(cmd="live")


async def shoot_live_cascade(feed: Feed, call, out: Path) -> None:
    """Clean HUD, follow camera, live at 1x: capture 0.6 s after the next live GF spike."""
    await call(
        "Runtime.evaluate",
        expression=f"document.querySelector('.cam[data-v=\"follow\"]').click(); {CLEAN_HUD}",
    )
    await feed.send(cmd="speed", value=1)
    await feed.live_until(0)
    seen = set(feed.last["gf_marks"])
    t_end = time.time() + 240
    while time.time() < t_end:
        await asyncio.sleep(0.02)
        f = feed.last
        if f["mode"] == "live" and set(f["gf_marks"]) - seen:
            seen |= set(f["gf_marks"])
            await asyncio.sleep(0.6)
            r = await call("Runtime.evaluate", expression=BADGE_TXT, returnByValue=True)
            if "wings (+" in r["result"]["result"].get("value", ""):
                break  # a full launch; a GF spike that drove no jump is shown too, but not shot
        busy = f["fly"]["mode"] in ("prep", "ballistic", "flight") or f["spider"]["mode"] == "lunge"
        if not busy:
            await feed.send(cmd="attack")  # keep strikes coming until the GF fires
            await asyncio.sleep(4.0)
    else:
        print("no live GF spike within 4 min: cascade shot skipped")
        return
    r = await call("Page.captureScreenshot", format="png")
    path = out / "9_showcase_cascade.png"
    path.write_bytes(base64.b64decode(r["result"]["data"]))
    r = await call("Runtime.evaluate", expression=BADGE_TXT, returnByValue=True)
    badge = r["result"]["result"].get("value")
    print(f"{path.relative_to(ROOT)}  t={feed.last['t']:.1f} ms  badge: {badge!a}")


async def shoot_live_pov_lunge(feed: Feed, call, out: Path) -> None:
    await call(
        "Runtime.evaluate",
        expression=f"{FULL_HUD}; document.querySelector('.cam[data-v=\"pov\"]').click()",
    )
    await feed.send(cmd="speed", value=0.1)
    for _ in range(6):
        await feed.send(cmd="attack")
        t_end = time.time() + 60
        while time.time() < t_end and feed.last["spider"]["mode"] != "lunge":
            await asyncio.sleep(0.01)
        if feed.last["spider"]["mode"] == "lunge":
            break
        await asyncio.sleep(3.0)
    await asyncio.sleep(0.25)
    f = feed.last
    r = await call("Page.captureScreenshot", format="png")
    path = out / "10_pov_live_lunge.png"
    path.write_bytes(base64.b64decode(r["result"]["data"]))
    r = await call("Runtime.evaluate", expression=POV_TXT, returnByValue=True)
    print(
        f"{path.relative_to(ROOT)}  t={f['t']:.1f} ms",
        f"spider={f['spider']['mode']} fly={f['fly']['mode']}",
    )
    print(f"   theta readout: {r['result']['result'].get('value')!a}")
    await feed.send(cmd="speed", value=1)


async def shoot_live_silenced(feed: Feed, call, out: Path) -> None:
    cam = "document.querySelector('.cam[data-v=\"follow\"]').click()"
    await call("Runtime.evaluate", expression=f"{cam}; {CLEAN_HUD}")
    await feed.send(cmd="silence", value={"GF": True, "LC4": False, "LPLC2": False})
    caught0 = feed.last["stats"]["caught"]
    t_end = time.time() + 120
    while time.time() < t_end and feed.last["stats"]["caught"] == caught0:
        if feed.last["spider"]["mode"] not in ("crouch", "lunge"):
            await feed.send(cmd="attack")
        await asyncio.sleep(2.0)
    await asyncio.sleep(0.5)
    r = await call("Page.captureScreenshot", format="png")
    path = out / "11_showcase_silenced.png"
    path.write_bytes(base64.b64decode(r["result"]["data"]))
    r = await call("Runtime.evaluate", expression=BADGE_TXT, returnByValue=True)
    print(f"{path.relative_to(ROOT)}  badge: {r['result']['result'].get('value')!a}")
    await feed.send(cmd="silence", value={"GF": False, "LC4": False, "LPLC2": False})


async def main() -> None:
    from websockets.asyncio.client import connect

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="shots")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument(
        "--plan", type=float, default=0.0, help="print a timeline for this many sim seconds"
    )
    ap.add_argument("--dusk", action="store_true", help="also save a dusk follow-cam shot")
    ap.add_argument("--web", default=None, help="serve this web/ folder instead of ./web")
    ap.add_argument("--gate4", action="store_true", help="also the POV and Showcase shots")
    a = ap.parse_args()

    server = start_server(a.port, a.web)
    chrome = None
    try:
        async with connect(f"ws://127.0.0.1:{a.port}/ws", max_size=2**24) as ws:
            await ws.recv()  # init
            feed = Feed(ws)
            pump = asyncio.create_task(feed.pump())
            if a.plan:
                await plan(feed, a.plan)
                pump.cancel()
                return
            out = ROOT / "data" / "runs" / "gate3_shots" / a.label
            out.mkdir(parents=True, exist_ok=True)
            profile = tempfile.mkdtemp(prefix="gate3_chrome_")
            chrome = subprocess.Popen(
                [
                    a.chrome,
                    "--headless=new",
                    f"--remote-debugging-port={CDP_PORT}",
                    f"--user-data-dir={profile}",
                    "--window-size=1600,900",
                    "--hide-scrollbars",
                    "--ignore-gpu-blocklist",
                    "--enable-gpu",
                    "--use-angle=d3d11",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "about:blank",
                ]
            )
            for _ in range(50):
                try:
                    tabs = json.loads(
                        urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json").read()
                    )
                    page = next(t for t in tabs if t["type"] == "page")
                    break
                except Exception:
                    time.sleep(0.2)
            async with connect(page["webSocketDebuggerUrl"], max_size=2**26) as cdp:
                n = 0

                async def call(method, **params):
                    nonlocal n
                    n += 1
                    await cdp.send(json.dumps({"id": n, "method": method, "params": params}))
                    while True:
                        r = json.loads(await cdp.recv())
                        if r.get("method") == "Runtime.exceptionThrown" or (
                            r.get("method") == "Runtime.consoleAPICalled"
                            and r["params"]["type"] in ("error", "warning")
                        ):
                            errors.append(json.dumps(r["params"])[:300])
                        if r.get("id") == n:
                            return r

                errors: list[str] = []
                await call("Runtime.enable")
                await call("Page.navigate", url=f"http://127.0.0.1:{a.port}/")
                for _ in range(100):
                    r = await call(
                        "Runtime.evaluate",
                        expression="document.getElementById('conn').style.display",
                        returnByValue=True,
                    )
                    if r["result"]["result"].get("value") == "none":
                        break
                    await asyncio.sleep(0.2)
                await asyncio.sleep(2.0)
                shots = SHOTS + (EXTRA if a.dusk else []) + (GATE4 if a.gate4 else [])
                await shoot(feed, call, out, shots)
                if a.gate4:
                    await shoot_live_cascade(feed, call, out)
                    await shoot_live_pov_lunge(feed, call, out)
                    await shoot_live_silenced(feed, call, out)
                expr = "JSON.stringify([window.__texMs, window.__texParts])"
                r = await call("Runtime.evaluate", expression=expr, returnByValue=True)
                print("texture build ms:", r["result"]["result"].get("value"))
                print(f"page errors/warnings: {len(errors)}")
                for e in errors:
                    print("  ", e)
            pump.cancel()
    finally:
        if chrome:
            chrome.terminate()
        server.terminate()
        with contextlib.suppress(Exception):
            server.wait(10)


asyncio.run(main())
