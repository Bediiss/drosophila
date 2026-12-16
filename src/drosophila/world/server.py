"""Local server: runs the world in a thread and streams it to the browser over a WebSocket.

One port serves both the static page (web/) and the WebSocket (/ws). Live mode: the world
runs at the selected speed (0.02x .. 5x; pause). Auto bullet-time: a GF spike drops the live
speed to 0.05x for 45 ms of world time, then eases back. Rewinding, scrubbing or jumping to a
GF marker pauses the world and plays back the DVR buffer (view only); "live" resumes.

Only the sim thread touches the world: commands arrive through a queue, and the sim thread
publishes a finished frame every 1/60 s (between ticks), which the senders just forward.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import mimetypes
import queue
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from drosophila.world.sim import FLAG, F, World, state_from_row
from drosophila.world.telemetry import Telemetry, phase_of

WEB = Path(__file__).resolve().parents[3] / "web"
SPEEDS = (0.02, 0.05, 0.1, 0.25, 1.0, 2.0, 5.0)
BULLET_SPEED, BULLET_MS, BULLET_EASE_MS = 0.05, 45.0, 15.0
TRACE_MS = 300
FRAME_S = 1 / 60  # publish cadence
MAX_BACKLOG_MS = 50.0  # when stepping falls behind, slow down instead of fast-forwarding later


def _fine_timer() -> None:
    """Windows sleeps in ~15.6 ms ticks by default; ask for 1 ms (no effect elsewhere)."""
    try:
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)
    except (AttributeError, OSError):
        pass


class Runner:
    def __init__(self, world: World):
        self.w = world
        self.cmds: queue.SimpleQueue = queue.SimpleQueue()
        self.carry = 0.0  # world time owed to the wall clock (ms)
        self.seq = 0
        self.pubs: deque = deque(maxlen=120)  # (seq, frame) published by the sim thread
        self.pub_t = world.t
        self.subs: set = set()  # (event loop, asyncio.Event) of each connected sender
        self.subs_lock = threading.Lock()
        self.speed = 1.0
        self.paused = False
        self.replay = False
        self.playhead = 0.0
        self.auto_bullet = True
        self.bullet_from: float | None = None
        self.eff_speed = 1.0
        self.realtime_factor = 0.0
        self.running = True
        self.reset_meter = False
        self.tel = Telemetry()
        self.w.gf_callback = self._on_gf

    def _on_gf(self, t: float) -> None:
        if self.auto_bullet:
            self.bullet_from = t
            self.carry = 0.0  # drop any backlog, or catching up would swallow the slow motion

    def effective_speed(self) -> float:
        s = self.speed
        if self.bullet_from is None:
            return s
        dt = self.w.t - self.bullet_from
        if dt < BULLET_MS:
            return min(s, BULLET_SPEED)
        if dt < BULLET_MS + BULLET_EASE_MS and s > BULLET_SPEED:
            a = (dt - BULLET_MS) / BULLET_EASE_MS  # ease in log-speed
            return math.exp(math.log(BULLET_SPEED) + a * (math.log(s) - math.log(BULLET_SPEED)))
        self.bullet_from = None
        return s

    def loop(self) -> None:
        _fine_timer()  # process-wide 1 ms timer: sleeps below are ~1 ms, not 15.6 ms
        last = time.perf_counter()
        next_pub = last
        win_t0, win_sim = last, self.w.t
        while self.running:
            while True:
                try:
                    msg = self.cmds.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._apply(msg)
                except Exception as e:  # keep the session alive on a bad message
                    print("bad command", msg, e)
            now = time.perf_counter()
            wall = now - last
            last = now
            if self.replay:
                if not self.paused:
                    span = self.w.dvr.span
                    self.playhead = min(self.playhead + wall * 1000.0 * self.speed, span[1])
                self.carry = 0.0
            elif not self.paused:
                eff = self.effective_speed()
                self.eff_speed = eff
                self.carry = min(self.carry + wall * 1000.0 * eff, MAX_BACKLOG_MS)
                t_start = time.perf_counter()
                ph = phase_of(self.w, self)
                sim0 = self.w.t
                while self.carry > 0:
                    tick = self.w.tick_size()  # from the world's state only (replayable)
                    if self.carry < tick:
                        break
                    ts = time.perf_counter()
                    self.w.step(tick)
                    te = time.perf_counter()
                    self.tel.add(ph, f"tick_ms@{tick:g}", (te - ts) * 1e3)
                    self.carry -= tick
                    if te >= next_pub:
                        break  # time to publish a frame; keep the backlog
                self.tel.add(ph, "chunk_ms", (time.perf_counter() - t_start) * 1e3)
                self.tel.add(ph, "backlog_ms", self.carry)
                self.tel.sim_ms[ph] += self.w.t - sim0
                self.tel.wall_s[ph] += wall
            now = time.perf_counter()
            if now >= next_pub:
                self._publish()
                next_pub += FRAME_S
                if next_pub < now:  # a tick overran a whole frame: re-sync, don't burst
                    next_pub = now + FRAME_S
            if self.reset_meter:  # the world jumped back in time (resume)
                win_t0, win_sim, self.reset_meter = now, self.w.t, False
            if now - win_t0 > 1.0:  # achieved world speed over the last second
                self.realtime_factor = (self.w.t - win_sim) / 1000.0 / (now - win_t0)
                win_t0, win_sim = now, self.w.t
            if self.replay or self.paused or self.carry < 1.0:  # caught up: yield a moment
                time.sleep(max(0.0, min(0.001, next_pub - time.perf_counter())))

    # ---- commands --------------------------------------------------------------------------
    def command(self, msg: dict) -> None:
        """Any thread: queue a command for the sim thread."""
        self.cmds.put(msg)

    def _apply(self, msg: dict) -> None:
        c = msg.get("cmd")
        w = self.w
        span = w.dvr.span
        if c == "pause":
            self.paused = True
        elif c == "play":
            self.paused = False
        elif c == "toggle":
            self.paused = not self.paused
        elif c == "speed":
            self.speed = float(msg["value"])
        elif c == "live":
            self.replay = False
            self.paused = False
        elif c in ("seek", "back", "gf_prev", "gf_next") and span is not None:
            if not self.replay:
                self.replay, self.playhead = True, span[1]
                self.paused = True
            if c == "seek":
                self.playhead = float(msg["t"])
            elif c == "back":
                self.playhead -= float(msg.get("ms", 2000))
            else:
                marks = w.dvr.gf_marks()
                if c == "gf_prev":
                    prev = [m for m in marks if m < self.playhead - 0.5]
                    self.playhead = (prev[-1] - 20.0) if prev else span[0]
                else:
                    nxt = [m for m in marks if m > self.playhead + 20.5]
                    self.playhead = (nxt[0] - 20.0) if nxt else span[1]
            self.playhead = min(max(self.playhead, span[0]), span[1])
        elif c == "swoop":
            if self.replay:
                self.replay = False
            self.paused = False
            w.swoop_now()
        elif c == "dive_rv":
            w.bird.dive_rv_ms = float(msg["value"])
        elif c == "silence":
            w.brain.set_silenced([k for k, on in msg["value"].items() if on])
        elif c == "resume" and self.replay and span is not None:
            # counterfactual: replay the recorded past exactly, then apply today's settings
            keep = (w.brain.silenced, w.spider.lunge_rv_ms, w.bird.dive_rv_ms)
            reached = w.resume_from(self.playhead)
            w.brain.set_silenced(keep[0])
            w.spider.lunge_rv_ms, w.bird.dive_rv_ms = keep[1], keep[2]
            w.events.append((reached, "resumed from here"))
            self.replay = False
            self.paused = False
            self.bullet_from = None
            self.reset_meter = True
        elif c == "telemetry":  # Gate 0: dump server (and client) timings to files
            srv = {"server": self.tel.summary(), "since_s": time.time() - self.tel.t0}
            path = Telemetry.save("server", srv)
            if msg.get("client"):
                Telemetry.save("client", msg["client"])
            self.last_dump = {"path": str(path), **srv}
            if msg.get("reset"):
                self.tel.reset()
        elif c == "attack":
            if self.replay:
                self.replay = False
            self.paused = False
            w.attack_now()
        elif c == "lunge_rv":
            w.spider.lunge_rv_ms = float(msg["value"])
        elif c == "tod":
            w.clock.tod = float(msg["value"]) % 1.0
        elif c == "clock_rate":
            w.clock.rate = float(msg["value"])
        elif c == "auto_bullet":
            self.auto_bullet = bool(msg["value"])
            if not self.auto_bullet:
                self.bullet_from = None

    # ---- frames ----------------------------------------------------------------------------
    def _publish(self) -> None:
        """Sim thread: build the frame now and wake every sender."""
        tb = time.perf_counter()
        msg, self.pub_t = self.frame(self.pub_t)
        ph = phase_of(self.w, self)
        msg["phase"] = ph
        self.seq += 1
        self.pubs.append((self.seq, msg))
        self.tel.add(ph, "frame_build_ms", (time.perf_counter() - tb) * 1e3)
        with self.subs_lock:
            subs = list(self.subs)
        for loop, ev in subs:
            with contextlib.suppress(RuntimeError):  # that page's event loop has closed
                loop.call_soon_threadsafe(ev.set)

    def frame(self, last_t: float) -> tuple[dict, float]:
        w = self.w
        span = w.dvr.span
        if self.replay and span is not None:
            t = self.playhead
            row = w.dvr.frame(t)
            st = state_from_row(row)
            mode = "replay"
        else:
            st = w.live_state()
            t = w.t
            row = None
            mode = "paused" if self.paused else "live"
        win = w.dvr.window(t, TRACE_MS) if span is not None else np.zeros((0, len(F)))
        spikes = w.dvr.spikes_between(last_t, t) if t > last_t else w.dvr.spikes_between(t - 1, t)
        gf_marks = w.dvr.gf_marks()
        flags = (
            int(row[F["flags"]])
            if row is not None
            else (int(win[-1, F["flags"]]) if len(win) else 0)
        )
        msg = {
            "type": "frame",
            "paused": self.paused,
            "mode": mode,
            "speed": self.speed,
            "eff_speed": self.eff_speed
            if mode == "live"
            else (0.0 if mode == "paused" else self.speed),
            "auto_bullet": self.auto_bullet,
            "rtf": round(self.realtime_factor, 1),
            **st,
            "lc4": float(win[-1, F["lc4"]]) if len(win) else 0.0,
            "lplc2": float(win[-1, F["lplc2"]]) if len(win) else 0.0,
            "trace": {
                "t0": float(win[0, F["t"]]) if len(win) else t,
                "r": np.round(win[:, F["vgf_r"]], 2).tolist(),
                "l": np.round(win[:, F["vgf_l"]], 2).tolist(),
                "theta": np.round(win[:, F["theta"]], 1).tolist(),
            },
            "spikes": spikes.tolist(),
            "buffer": list(span) if span else [0.0, 0.0],
            "gf_marks": gf_marks[-60:],
            "hidden": bool(flags & FLAG["hidden"]),
            "events": [[round(a, 1), b] for a, b in w.events[-6:]],
            "stats": dict(w.stats),
            "lunge_rv": w.spider.lunge_rv_ms,
            "dive_rv": w.bird.dive_rv_ms,
            "silenced": list(w.brain.silenced) if hasattr(w.brain, "silenced") else [],
            "can_resume": bool(w.snaps) and mode == "replay",
            "clock_rate": w.clock.rate,
        }
        return msg, t


def neuron_layout(brain) -> dict:
    """Group labels for the 1,099-neuron raster."""
    groups = np.full(brain.n, "other", dtype=object)
    for i in brain.lc4:
        groups[i] = "LC4"
    for i in brain.lplc2:
        groups[i] = "LPLC2"
    for name in ("GF", "TTMn", "PSI", "DLMn"):
        for i in brain.cells[name]:
            groups[i] = name
    return {"groups": groups.tolist()}


async def serve(runner: Runner, host: str, port: int, on_ready=None) -> None:
    from websockets.asyncio.server import serve as ws_serve
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    def process_request(connection, request):
        path = request.path.split("?")[0]
        if path == "/ws":
            return None
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        f = (WEB / rel).resolve()
        if WEB not in f.parents or not f.is_file():
            return connection.respond(404, "not found\n")
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix == ".js":
            ctype = "text/javascript"
        return Response(
            200, "OK", Headers({"Content-Type": ctype, "Cache-Control": "no-cache"}), f.read_bytes()
        )

    async def handler(ws):
        w = runner.w
        await ws.send(
            json.dumps(
                {
                    "type": "init",
                    "arena": w.arena.describe(),
                    "neurons": neuron_layout(w.brain),
                    "threshold_mv": 4.0,
                    "buffer_s": w.dvr.n / 1000.0,
                }
            )
        )

        async def reader():
            async for m in ws:
                try:
                    runner.command(json.loads(m))
                except Exception as e:  # keep the session alive on a bad message
                    print("bad command", m, e)

        rt = asyncio.create_task(reader())
        ev = asyncio.Event()
        sub = (asyncio.get_running_loop(), ev)
        with runner.subs_lock:
            runner.subs.add(sub)
        last_seq = runner.seq
        last_send = None
        try:
            while True:
                await ev.wait()
                ev.clear()
                new = [(s, m) for s, m in list(runner.pubs) if s > last_seq]
                if not new:
                    continue
                last_seq = new[-1][0]
                msg = dict(new[-1][1])
                if len(new) > 1:  # this page fell behind: keep the spikes of skipped frames
                    msg["spikes"] = sorted({i for _, m in new for i in m["spikes"]})
                if getattr(runner, "last_dump", None) is not None:
                    msg["telemetry"], runner.last_dump = runner.last_dump, None
                data = json.dumps(msg)
                now = time.perf_counter()
                if last_send is not None:
                    runner.tel.add(msg["phase"], "send_interval_ms", (now - last_send) * 1e3)
                runner.tel.add(msg["phase"], "msg_kb", len(data) / 1024)
                last_send = now
                await ws.send(data)
        except Exception as e:  # a closed page ends the session; anything else is a bug
            from websockets.exceptions import ConnectionClosed

            if not isinstance(e, ConnectionClosed):
                import traceback

                traceback.print_exc()
        finally:
            with runner.subs_lock:
                runner.subs.discard(sub)
            rt.cancel()

    async with ws_serve(
        handler, host, port, process_request=process_request, max_size=2**22
    ) as server:
        if on_ready:
            on_ready()
        await server.serve_forever()
