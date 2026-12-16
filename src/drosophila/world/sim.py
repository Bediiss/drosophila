"""The living world: clock, fly, spider and the real brain, stepped together, plus the DVR.

One world step is 1 ms (10 brain steps) or 0.1 ms (1 brain step; used in slow motion so the
picture stays smooth). Each step:
1. the clock, the spider and the fly move (scripted controllers);
2. the fly's view of the spider (exact sphere projection from its eye, 0 in the rear blind
   spot or behind cover) is sampled every 0.1 ms and fed to the real brain;
3. the brain's TTMn / DLMn spikes trigger the jump and the wing force;
4. the spider catches the fly if they touch;
5. every 1 ms of world time a DVR frame is recorded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drosophila.world.arena import Arena, default_arena
from drosophila.world.creatures import SPIDER_R, Fly, Spider, seen_theta, touching

DAY_MS = 120_000.0  # one full day at 1x


@dataclass
class Clock:
    tod: float = 0.35  # time of day, 0 = midnight, 0.5 = noon
    rate: float = 1.0  # clock speed multiplier (0 = frozen)

    def advance(self, dt_ms: float) -> None:
        self.tod = (self.tod + self.rate * dt_ms / DAY_MS) % 1.0

    @property
    def sun_elev(self) -> float:  # -1 .. 1
        return -math.cos(2 * math.pi * self.tod)

    @property
    def is_day(self) -> bool:
        return self.sun_elev > -0.05


# ---- DVR ---------------------------------------------------------------------------------
FIELDS = (
    "t",
    "fx",
    "fy",
    "fz",
    "fyaw",
    "fpitch",
    "fleg",
    "fwing",
    "fmode",
    "sx",
    "sy",
    "sz",
    "syaw",
    "sleg",
    "smode",
    "theta",
    "lc4",
    "lplc2",
    "vgf_r",
    "vgf_l",
    "tod",
    "flags",
)
F = {k: i for i, k in enumerate(FIELDS)}
FLAG = {
    "escape": 256,
    "gf": 1,
    "ttmn": 2,
    "dlmn": 4,
    "takeoff": 8,
    "caught": 16,
    "blind": 32,
    "occluded": 64,
    "hidden": 128,
}


class DVR:
    """Ring buffer of the last `seconds` of the world at 1 ms: one float row per ms plus a
    packed bitset of which of the n neurons spiked in that ms."""

    def __init__(self, n_neurons: int, seconds: float = 20.0):
        self.n = int(seconds * 1000)
        self.rows = np.zeros((self.n, len(FIELDS)))
        self.bits = np.zeros((self.n, (n_neurons + 7) // 8), np.uint8)
        self.count = 0  # frames written in total
        self.n_neurons = n_neurons
        self.marks: list[float] = []  # GF spike frames, kept in step with the buffer

    def push(self, row: np.ndarray, spiked: np.ndarray) -> None:
        i = self.count % self.n
        self.rows[i] = row
        self.bits[i] = np.packbits(spiked)[: self.bits.shape[1]]
        self.count += 1
        if int(row[F["flags"]]) & FLAG["gf"]:
            self.marks.append(float(row[0]))
        if self.marks and self.count > self.n:
            oldest = self.rows[self.count % self.n, 0]
            while self.marks and self.marks[0] < oldest:
                self.marks.pop(0)

    @property
    def span(self) -> tuple[float, float] | None:
        if self.count == 0:
            return None
        first = max(0, self.count - self.n)
        return float(self.rows[first % self.n, 0]), float(self.rows[(self.count - 1) % self.n, 0])

    def _index(self, t: float) -> int | None:
        """Ring index of the latest frame at or before time t (frames are 1 ms apart)."""
        span = self.span
        if span is None:
            return None
        t = min(max(t, span[0]), span[1])
        back = int(round(span[1] - t))
        return (self.count - 1 - back) % self.n

    def frame(self, t: float) -> np.ndarray | None:
        i = self._index(t)
        return None if i is None else self.rows[i]

    def window(self, t: float, ms: int) -> np.ndarray:
        """Rows for the `ms` frames ending at t (oldest first; fewer at the buffer start)."""
        span = self.span
        if span is None:
            return np.zeros((0, len(FIELDS)))
        t = min(max(t, span[0]), span[1])
        k = min(ms, int(round(t - span[0])) + 1)
        end = self._index(t)
        idx = (end - np.arange(k)[::-1]) % self.n
        return self.rows[idx]

    def spikes_between(self, t0: float, t1: float) -> np.ndarray:
        """Neurons that spiked in (t0, t1] (union), from the bitsets."""
        span = self.span
        if span is None or t1 <= t0:
            return np.zeros(0, np.int64)
        t0, t1 = max(t0, span[0] - 1), min(t1, span[1])
        k = int(round(t1 - t0))
        if k <= 0:
            return np.zeros(0, np.int64)
        end = self._index(t1)
        idx = (end - np.arange(min(k, 400))) % self.n
        u = np.bitwise_or.reduce(self.bits[idx], axis=0)
        return np.nonzero(np.unpackbits(u)[: self.n_neurons])[0]

    def gf_marks(self) -> list[float]:
        return list(self.marks)


# ---- world -------------------------------------------------------------------------------
class World:
    def __init__(self, brain, arena: Arena | None = None, seed: int = 0):
        self.brain = brain
        self.arena = arena or default_arena()
        self.clock = Clock()
        self.fly = Fly(p=np.array([-10.0, 10.0, 0.0]), yaw=0.3, rng=np.random.default_rng(seed + 1))
        self.spider = Spider(rng=np.random.default_rng(seed + 2))
        self.t = 0.0  # ms
        self.dvr = DVR(brain.n)
        self._acc_spiked = np.zeros(brain.n, bool)
        self._acc_flags = 0
        self._acc_rates = np.zeros(2)
        self._acc_n = 0
        self._next_frame = 1.0  # DVR frames at every whole ms
        self.theta = 0.0
        self.view = "visible"
        self.last_vgf = np.zeros(2)
        self.events: list[tuple[float, str]] = []  # recent (t, name) for the HUD
        self.gf_callback = None  # called with the GF spike time (auto bullet-time)
        self.gf_idx = set(brain.gf.tolist())
        self.ttmn_idx = set(brain.cells["TTMn"])
        self.dlmn_idx = set(brain.cells["DLMn"])
        self.stats = {"gf_spikes": 0, "escapes": 0, "caught": 0, "attacks": 0}

    def _view(self, fly_eye, yaw, centre) -> tuple[float, str]:
        return seen_theta(fly_eye, yaw, centre, SPIDER_R, self.arena)

    def attack_now(self) -> None:
        self.spider.attack_now(self.t, self.fly, self.arena)
        self.stats["attacks"] += 1

    def busy(self) -> bool:
        """Does the world need 1 ms steps now (rather than 5 ms)? Strikes, jumps, flights,
        and a threat large enough (> 10 deg) to drive the loom encoder noticeably."""
        return (
            self.spider.mode in ("crouch", "lunge")
            or self.fly.mode in ("prep", "ballistic", "flight", "caught")
            or self.theta > 10.0
        )

    def _pose(self) -> np.ndarray:
        f, s = self.fly, self.spider
        return np.array(
            [
                f.p[0],
                f.p[1],
                f.p[2],
                f.yaw,
                f.pitch,
                f.leg_phase,
                f.wings,
                s.p[0],
                s.p[1],
                s.p[2],
                s.yaw,
                s.leg_phase,
            ]
        )

    def step(self, dt: float) -> None:
        """Advance dt ms (0.1, 1 or 5). The brain always steps every 0.1 ms (theta interpolated
        within the world step); DVR frames are recorded every 1 ms with the brain data of that
        exact millisecond."""
        n_sub = max(1, int(round(dt / self.brain.dt)))
        t0 = self.t
        is_day = self.clock.is_day
        eye0, c0 = self.fly.eye, self.spider.centre
        pose0 = self._pose()
        self.clock.advance(dt)
        self.spider.step(t0, dt, self.fly, self.arena, is_day)
        self.fly.step(t0, dt, self.arena, is_day, self.spider)
        eye1, yaw1, c1 = self.fly.eye, self.fly.yaw, self.spider.centre
        pose1 = self._pose()
        # what the fly sees: visibility (blind spot, cover) decided once per step at its end,
        # the angular size itself every 0.1 ms (positions interpolated within the step)
        _, view = self._view(eye1, yaw1, c1)
        th = np.zeros(n_sub)
        if view in ("visible", "touch"):
            for k in range(n_sub):
                a = (k + 1) / n_sub
                e = eye0 + a * (eye1 - eye0)
                c = c0 + a * (c1 - c0)
                d = math.sqrt((c[0] - e[0]) ** 2 + (c[1] - e[1]) ** 2 + (c[2] - e[2]) ** 2)
                th[k] = 180.0 if d <= SPIDER_R else math.degrees(2.0 * math.asin(SPIDER_R / d))
        self.theta, self.view = float(th[-1]), view
        step0 = self.brain.step
        res = self.brain.tick(th)
        self.last_vgf = res.v_gf[-1]
        sp_flag = np.zeros(len(res.spikes), np.int64)
        for j, (nrn, step) in enumerate(res.spikes):
            ts = step * self.brain.dt
            if nrn in self.gf_idx:
                sp_flag[j] = FLAG["gf"]
                self.stats["gf_spikes"] += 1
                self.events.append((ts, "GF spike"))
                if self.gf_callback:
                    self.gf_callback(ts)
            elif nrn in self.ttmn_idx:
                sp_flag[j] = FLAG["ttmn"]
                if self.fly.can_escape:
                    self.fly.ttm(ts, self.spider.p if self.spider.mode != "feed" else None)
                    self.stats["escapes"] += 1
                    self.events.append((ts, "TTMn -> jump"))
            elif nrn in self.dlmn_idx:
                sp_flag[j] = FLAG["dlmn"]
                if self.fly.t_wings is None and self.fly.mode in ("prep", "ballistic"):
                    self.events.append((ts, "DLMn -> wings"))
                self.fly.dlm(ts)
        tick_flags = 0
        if self.fly.mode == "ballistic" and self.fly.t_mode >= t0:
            tick_flags |= FLAG["takeoff"]
        if (
            self.fly.mode not in ("caught",)
            and self.spider.mode in ("lunge", "crouch", "stalk")
            and touching(self.fly, self.spider)
        ):
            self.fly.set("caught", self.t)
            self.fly.respawn_at = self.t + 2500.0
            self.spider.set("feed", self.t)
            self.stats["caught"] += 1
            self.events.append((self.t, "caught"))
            tick_flags |= FLAG["caught"]
        if view == "blind":
            tick_flags |= FLAG["blind"]
        elif view == "occluded":
            tick_flags |= FLAG["occluded"]
        if self.arena.sheltered(self.fly.p):
            tick_flags |= FLAG["hidden"]
        if self.fly.escape:
            tick_flags |= FLAG["escape"]
        t1 = t0 + dt
        self.t = t1
        # DVR: one frame per 1 ms boundary inside this step, with that millisecond's brain data
        k_sp = res.spikes[:, 1] - step0 if len(res.spikes) else np.zeros(0, np.int64)
        start = 0
        while self._next_frame <= t1 + 1e-9:
            b = self._next_frame
            end = min(n_sub, max(start, int(round((b - t0) / self.brain.dt))))
            if len(k_sp):
                sel = (k_sp >= start) & (k_sp < end)
                if sel.any():
                    self._acc_spiked[res.spikes[sel, 0]] = True
                    self._acc_flags |= int(np.bitwise_or.reduce(sp_flag[sel]))
            if end > start:
                self._acc_rates += res.rates[start:end].sum(axis=0)
                self._acc_n += end - start
            a = (b - t0) / dt
            pose = pose0 + a * (pose1 - pose0)
            for i in (3, 10):  # yaw: no interpolation across the wrap
                if abs(pose1[i] - pose0[i]) > math.pi:
                    pose[i] = pose1[i]
            k = max(end - 1, 0)
            self._record(b, pose, float(th[k]), res.v_gf[k], self._acc_flags | tick_flags)
            start = end
            self._next_frame += 1.0
        if start < n_sub:  # the rest belongs to the next frame
            if len(k_sp):
                sel = k_sp >= start
                if sel.any():
                    self._acc_spiked[res.spikes[sel, 0]] = True
                    self._acc_flags |= int(np.bitwise_or.reduce(sp_flag[sel]))
            self._acc_rates += res.rates[start:].sum(axis=0)
            self._acc_n += n_sub - start
        if len(self.events) > 40:
            self.events = [e for e in self.events if e[0] > self.t - 3000.0]

    def _record(self, t_frame, pose, theta, vgf, flags) -> None:
        f, s = self.fly, self.spider
        rates = self._acc_rates / max(self._acc_n, 1)
        row = np.array(
            [
                round(t_frame, 3),
                pose[0],
                pose[1],
                pose[2],
                pose[3],
                pose[4],
                pose[5],
                pose[6],
                FLY_MODE_ID[f.mode],
                pose[7],
                pose[8],
                pose[9],
                pose[10],
                pose[11],
                SPIDER_MODE_ID[s.mode],
                theta,
                rates[0],
                rates[1],
                vgf[0],
                vgf[1],
                self.clock.tod,
                float(flags),
            ]
        )
        self.dvr.push(row, self._acc_spiked)
        self._acc_spiked[:] = False
        self._acc_flags = 0
        self._acc_rates[:] = 0.0
        self._acc_n = 0

    def live_state(self) -> dict:
        f, s = self.fly, self.spider
        return {
            "t": self.t,
            "fly": {
                "p": f.p.tolist(),
                "yaw": f.yaw,
                "pitch": f.pitch,
                "leg": f.leg_phase,
                "wing": f.wings,
                "mode": f.mode,
                "label": fly_label(f.mode, f.escape, self.arena.sheltered(f.p), f.p[2] > 0.5),
            },
            "spider": {
                "p": s.p.tolist(),
                "yaw": s.yaw,
                "leg": s.leg_phase,
                "mode": s.mode,
                "label": s.label,
            },
            "theta": self.theta,
            "view": self.view,
            "tod": self.clock.tod,
        }


from drosophila.world.creatures import FLY_MODES, SPIDER_LABEL, SPIDER_MODES, fly_label  # noqa: E402

FLY_MODE_ID = {m: i for i, m in enumerate(FLY_MODES)}
SPIDER_MODE_ID = {m: i for i, m in enumerate(SPIDER_MODES)}


def state_from_row(row: np.ndarray) -> dict:
    """The HUD/scene state for a DVR frame (replay)."""
    flags = int(row[F["flags"]])
    fmode = FLY_MODES[int(row[F["fmode"]])]
    smode = SPIDER_MODES[int(row[F["smode"]])]
    fz = float(row[F["fz"]])
    view = (
        "blind"
        if flags & FLAG["blind"]
        else ("occluded" if flags & FLAG["occluded"] else "visible")
    )
    return {
        "t": float(row[F["t"]]),
        "fly": {
            "p": [float(row[F["fx"]]), float(row[F["fy"]]), fz],
            "yaw": float(row[F["fyaw"]]),
            "pitch": float(row[F["fpitch"]]),
            "leg": float(row[F["fleg"]]),
            "wing": float(row[F["fwing"]]),
            "mode": fmode,
            "label": fly_label(
                fmode, bool(flags & FLAG["escape"]), bool(flags & FLAG["hidden"]), fz > 0.5
            ),
        },
        "spider": {
            "p": [float(row[F["sx"]]), float(row[F["sy"]]), float(row[F["sz"]])],
            "yaw": float(row[F["syaw"]]),
            "leg": float(row[F["sleg"]]),
            "mode": smode,
            "label": SPIDER_LABEL.get(smode, smode),
        },
        "theta": float(row[F["theta"]]),
        "view": view,
        "tod": float(row[F["tod"]]),
    }
