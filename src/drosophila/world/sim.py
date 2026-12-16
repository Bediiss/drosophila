"""The living world: clock, fly, spider, bird and the real brain, stepped together, plus the DVR.

Each world step (0.1, 1 or 5 ms, chosen from the world's state alone, so a run is reproducible
from any snapshot):
1. the clock, the predators and the fly move (scripted controllers; the fly's vigilance reacts
   to what it sees, but never jumps on its own);
2. what the fly sees of each predator (exact sphere projection from its eye; 0 in the rear
   blind spot or behind cover) is sampled every 0.1 ms; the larger one drives the frozen causal
   encoder (a switch between predators is fed as a fresh appearance: no fake expansion);
3. the brain's TTMn / DLMn spikes trigger the jump and the wing force;
4. a predator catches the fly if they touch;
5. every 1 ms of world time a DVR frame is recorded, and every 100 ms a full snapshot (brain +
   world), from which "resume from here" replays deterministically.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from drosophila.world.arena import Arena, default_arena
from drosophila.world.creatures import (
    BIRD_LABEL,
    BIRD_MODES,
    BIRD_R,
    FLY_MODES,
    SPIDER_LABEL,
    SPIDER_MODES,
    SPIDER_R,
    Bird,
    Fly,
    Spider,
    bird_touching,
    fly_label,
    seen_theta,
    touching,
)

DAY_MS = 120_000.0  # one full day at 1x
NIGHT_RATE = 6.0  # the clock runs this much faster at night (pacing: shorter nights)
PACE_MS = 7000.0  # no strike for this long: call a predator in (bird visit / spider hunts); 0 = off
SNAP_MS = 100.0  # snapshot interval for resume-from-rewind


@dataclass
class Clock:
    tod: float = 0.35  # time of day, 0 = midnight, 0.5 = noon
    rate: float = 1.0  # clock speed multiplier (0 = frozen)

    def advance(self, dt_ms: float) -> None:
        night = NIGHT_RATE if not self.is_day else 1.0
        self.tod = (self.tod + self.rate * night * dt_ms / DAY_MS) % 1.0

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
    "froll",
    "bx",
    "by",
    "bz",
    "byaw",
    "bpitch",
    "broll",
    "bmode",
    "bflap",
    "threat",
)
F = {k: i for i, k in enumerate(FIELDS)}
FLAG = {
    "gf": 1,
    "ttmn": 2,
    "dlmn": 4,
    "takeoff": 8,
    "caught": 16,
    "blind": 32,
    "occluded": 64,
    "hidden": 128,
    "escape": 256,
}
THREATS = ("none", "spider", "bird")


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
        self.floor = 0  # frames below this index were overwritten (see truncate)

    def push(self, row: np.ndarray, spiked: np.ndarray) -> None:
        i = self.count % self.n
        self.rows[i] = row
        self.bits[i] = np.packbits(spiked)[: self.bits.shape[1]]
        self.count += 1
        if int(row[F["flags"]]) & FLAG["gf"]:
            self.marks.append(float(row[0]))
        if self.marks and self.count > self.n:
            oldest = self.span[0]
            while self.marks and self.marks[0] < oldest:
                self.marks.pop(0)

    @property
    def span(self) -> tuple[float, float] | None:
        if self.count == 0:
            return None
        first = self.first
        return float(self.rows[first % self.n, 0]), float(self.rows[(self.count - 1) % self.n, 0])

    @property
    def first(self) -> int:
        """Index of the oldest valid frame."""
        return max(0, self.count - self.n, self.floor)

    def truncate(self, count: int) -> None:
        """Drop every frame from index `count` on (resume from rewind). In a wrapped ring the
        dropped frames had overwritten the oldest ones, so those are gone too."""
        self.floor = max(self.floor, self.count - self.n)
        if count < self.floor:
            raise ValueError("that moment is no longer in the buffer")
        self.count = count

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
        self.seed = seed
        self.arena = arena or default_arena()
        self.clock = Clock()
        self.fly = Fly(p=np.array([-10.0, 10.0, 0.0]), yaw=0.3, rng=np.random.default_rng(seed + 1))
        self.spider = Spider(rng=np.random.default_rng(seed + 2))
        self.bird = Bird(rng=np.random.default_rng(seed + 3))
        self.t = 0.0  # ms
        self.dvr = DVR(brain.n)
        self._acc_spiked = np.zeros(brain.n, bool)
        self._acc_flags = 0
        self._acc_rates = np.zeros(2)
        self._acc_n = 0
        self._next_frame = 1.0  # DVR frames at every whole ms
        self.theta = 0.0
        self.view = "visible"
        self.threat = "none"  # which predator drives the brain now
        self.last_vgf = np.zeros(2)
        self.events: list[tuple[float, str]] = []  # recent (t, name) for the HUD
        self.gf_callback = None  # called with the GF spike time (auto bullet-time)
        self.gf_idx = set(brain.gf.tolist())
        self.ttmn_idx = set(brain.cells["TTMn"])
        self.dlmn_idx = set(brain.cells["DLMn"])
        self.stats = {"gf_spikes": 0, "escapes": 0, "caught": 0, "attacks": 0, "swoops": 0}
        self.snaps: list[tuple[float, int, dict]] = []  # (t, dvr count, payload)
        self._views_key: tuple | None = None  # memo of _views (exact inputs)
        self._views_val = None
        self._snap_k = 0
        self._last_attack = 0.0  # start of the latest spider crouch or bird dive (pacing)
        if hasattr(brain, "reseed"):
            brain.reseed(self._snap_seed(0))

    # ---- actions -----------------------------------------------------------------------------
    def attack_now(self) -> None:
        self.spider.attack_now(self.t, self.fly, self.arena)
        self.stats["attacks"] += 1

    def swoop_now(self) -> None:
        self.bird.swoop_now(self.t, self.fly, self.arena)
        self.stats["swoops"] += 1

    # ---- stepping ----------------------------------------------------------------------------
    def tick_size(self) -> float:
        """World step from the state alone (never from playback speed), so replays match:
        0.1 ms around strikes and jumps, 1 ms while something is going on (a crouched spider
        waiting to strike included), 5 ms when calm."""
        f, s, b = self.fly, self.spider, self.bird
        if f.mode in ("prep", "ballistic") or s.mode == "lunge" or b.mode == "dive":
            return 0.1
        if (
            s.mode == "crouch"
            or f.mode in ("flight", "caught", "alert", "evade")
            or self.theta > 10.0
            or b.mode in ("climb", "carry")
        ):
            return 1.0
        return 5.0

    def busy(self) -> bool:
        return self.tick_size() < 5.0

    def _pose(self) -> np.ndarray:
        f, s, b = self.fly, self.spider, self.bird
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
                f.roll,
                b.p[0],
                b.p[1],
                b.p[2],
                b.yaw,
                b.pitch,
                b.roll,
                b.flap,
            ]
        )

    def _views(self, eye, yaw):
        """(theta, view) of the spider and of the bird from this eye. A pure function of the
        positions: the next step starts where this one ended, so its _perceive reuses this."""
        c, present = self.spider.centre, self.bird.present
        key = (*eye, yaw, *c, present, *(self.bird.p if present else ()))
        if key == self._views_key:
            return self._views_val
        sp = seen_theta(eye, yaw, c, SPIDER_R, self.arena)
        bd = seen_theta(eye, yaw, self.bird.p, BIRD_R, self.arena) if present else (0.0, "away")
        self._views_key, self._views_val = key, (sp, bd)
        return sp, bd

    def _perceive(self) -> None:
        """Hand the fly what it sees (for its scripted vigilance; the brain gets theta)."""
        (ts, _), (tb, _) = self._views(self.fly.eye, self.fly.yaw)
        if max(ts, tb) <= 0.0:
            self.fly.threat = None
        elif ts >= tb:
            self.fly.threat = {"theta": ts, "pos": self.spider.p.copy(), "kind": "spider"}
        else:
            self.fly.threat = {"theta": tb, "pos": self.bird.p.copy(), "kind": "bird"}

    def step(self, dt: float) -> None:
        """Advance dt ms (a multiple of 0.1). The brain always steps every 0.1 ms."""
        n_sub = max(1, int(round(dt / self.brain.dt)))
        t0 = self.t
        is_day = self.clock.is_day
        eye0, c0, b0 = self.fly.eye, self.spider.centre, self.bird.p.copy()
        rs0, rb0 = self.spider.loom_r, self.bird.loom_r
        pose0 = self._pose()
        self.clock.advance(dt)
        self._perceive()
        self.spider.step(t0, dt, self.fly, self.arena, is_day)
        self.bird.step(t0, dt, self.fly, self.arena, is_day)
        self.fly.step(t0, dt, self.arena, is_day, self.spider, self.bird)
        self._pace(t0, is_day)
        eye1, yaw1, c1, b1 = self.fly.eye, self.fly.yaw, self.spider.centre, self.bird.p.copy()
        rs1, rb1 = self.spider.loom_r, self.bird.loom_r
        pose1 = self._pose()
        # what the fly sees: visibility decided once per step (at its end), angular sizes every
        # 0.1 ms (positions interpolated); the larger visible predator drives the encoder
        (_, vs), (_, vb) = self._views(eye1, yaw1)
        th = np.zeros(n_sub)
        who = np.zeros(n_sub, np.int64)
        for k in range(n_sub):
            a = (k + 1) / n_sub
            e = eye0 + a * (eye1 - eye0)
            best, kind = 0.0, 0
            if vs in ("visible", "touch"):
                c = c0 + a * (c1 - c0)
                best, kind = _sphere_deg(e, c, rs0 + a * (rs1 - rs0)), 1
            if vb in ("visible", "touch"):
                tb = _sphere_deg(e, b0 + a * (b1 - b0), rb0 + a * (rb1 - rb0))
                if tb > best:
                    best, kind = tb, 2
            th[k], who[k] = best, kind
        prev = THREATS.index(self.threat)
        for k in range(n_sub):  # a switch between two visible predators = a fresh appearance
            if who[k] and prev and who[k] != prev:
                th[k] = 0.0
            prev = who[k]
        self.theta = float(th[-1])
        self.threat = THREATS[int(who[-1])]
        self.view = vs if self.threat != "bird" else vb
        if self.threat == "none":
            self.view = (
                vs
                if vs in ("blind", "occluded")
                else (vb if vb in ("blind", "occluded") else "visible")
            )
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
                    away = self._threat_xy()
                    self.fly.ttm(ts, away, self.arena)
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
        if self.fly.mode != "caught":
            by = None
            if self.spider.mode in ("lunge", "crouch", "stalk") and touching(self.fly, self.spider):
                by = "spider"
                self.spider.set("feed", self.t)
            elif bird_touching(self.fly, self.bird):
                by = "bird"
                self.bird.set("carry", self.t)
            if by:
                self.fly.set("caught", self.t)
                self.fly.caught_by = by
                self.fly.respawn_at = self.t + 2500.0
                self.stats["caught"] += 1
                self.events.append((self.t, f"caught by the {by}"))
                tick_flags |= FLAG["caught"]
        if self.view == "blind":
            tick_flags |= FLAG["blind"]
        elif self.view == "occluded":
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
            for i in (3, 10, 16):  # yaw: no interpolation across the wrap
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
        if self.t >= (self._snap_k + 1) * SNAP_MS - 1e-9:
            self._snapshot()

    def _pace(self, t: float, is_day: bool) -> None:
        """Pacing (game rule, Gate 2): after PACE_MS without a strike, call a predator in. By
        day the bird comes back if it is away; a hungry spider heads for the fly (or searches
        the cover it is under). They still strike only by their own rules."""
        s, b = self.spider, self.bird
        if s.mode == "crouch":
            self._last_attack = max(self._last_attack, s.t_mode)
        if b.mode == "dive":
            self._last_attack = max(self._last_attack, b.t_mode)
        if PACE_MS <= 0.0 or t - self._last_attack < PACE_MS or self.fly.mode == "caught":
            return
        if is_day and b.mode == "away":
            b.next_visit = min(b.next_visit, t)
        if s.mode in ("patrol", "search") and t >= s.sated_until:
            sid = self.arena.shelter_id(self.fly.p)
            if sid is not None and (s.mode == "patrol" or s.search_sid != sid):
                s.search_sid = sid
                s._start_search(t, self.arena)
            elif sid is None:
                s.set("patrol", t)
                s.goal = self.fly.p.copy()

    def _threat_xy(self):
        if self.threat == "bird":
            return self.bird.p
        if self.spider.mode != "feed":
            return self.spider.p
        return None

    def _record(self, t_frame, pose, theta, vgf, flags) -> None:
        f, s, b = self.fly, self.spider, self.bird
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
                pose[12],
                pose[13],
                pose[14],
                pose[15],
                pose[16],
                pose[17],
                pose[18],
                BIRD_MODE_ID[b.mode],
                pose[19],
                THREATS.index(self.threat),
            ]
        )
        self.dvr.push(row, self._acc_spiked)
        self._acc_spiked[:] = False
        self._acc_flags = 0
        self._acc_rates[:] = 0.0
        self._acc_n = 0

    # ---- snapshots and resume ------------------------------------------------------------------
    def _snap_seed(self, k: int) -> int:
        return (self.seed * 1_000_003 + 7919 * k + 12345) & 0x7FFFFFFF

    _STATE = (
        "t",
        "fly",
        "spider",
        "bird",
        "clock",
        "theta",
        "view",
        "threat",
        "last_vgf",
        "_acc_spiked",
        "_acc_flags",
        "_acc_rates",
        "_acc_n",
        "_next_frame",
        "events",
        "stats",
        "_snap_k",
        "_last_attack",
    )

    def _snapshot(self) -> None:
        """Every 100 ms: brain + world state, then restart the brain's random stream from a
        seed tied to this snapshot, so replaying from it reproduces the run exactly."""
        self._snap_k += 1
        payload = {k: copy.deepcopy(getattr(self, k)) for k in self._STATE}
        if hasattr(self.brain, "snapshot"):
            payload["brain"] = self.brain.snapshot()
            self.brain.reseed(self._snap_seed(self._snap_k))
        payload["marks"] = list(self.dvr.marks)
        self.snaps.append((self.t, self.dvr.count, payload))
        span = self.dvr.span
        while self.snaps and span and self.snaps[0][0] < span[0]:
            self.snaps.pop(0)

    def resume_from(self, target_t: float) -> float:
        """Restore the latest snapshot at or before target_t, drop everything recorded after it,
        and replay deterministically up to target_t (to the end of the world step containing
        it: exact while something is happening, at most 5 ms later when calm). Returns the
        time reached. With nothing changed, the replay is identical to the recording."""
        # a snapshot is usable only if its frames are still in the buffer after truncation
        floor = max(self.dvr.floor, self.dvr.count - self.dvr.n)
        cands = [s for s in self.snaps if s[0] <= target_t + 1e-9 and s[1] >= floor]
        if not cands:
            raise ValueError("no snapshot at or before that time (too far back?)")
        t_snap, count, payload = cands[-1]
        for k in self._STATE:
            setattr(self, k, copy.deepcopy(payload[k]))
        if "brain" in payload:
            self.brain.restore(payload["brain"])
            self.brain.reseed(self._snap_seed(self._snap_k))
        self.dvr.truncate(count)
        self.dvr.marks = [m for m in payload["marks"] if m <= t_snap + 1e-9]
        self.snaps = [s for s in self.snaps if s[0] <= t_snap + 1e-9]
        while self.t < target_t - 1e-6:  # the same steps as the original run, so the branch
            self.step(self.tick_size())  # continues on its grid (stops at most one step late)
        return self.t

    def live_state(self) -> dict:
        f, s, b = self.fly, self.spider, self.bird
        return {
            "t": self.t,
            "fly": {
                "p": f.p.tolist(),
                "yaw": f.yaw,
                "pitch": f.pitch,
                "roll": f.roll,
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
            "bird": {
                "p": b.p.tolist(),
                "yaw": b.yaw,
                "pitch": b.pitch,
                "roll": b.roll,
                "flap": b.flap,
                "mode": b.mode,
                "label": b.label,
            },
            "theta": self.theta,
            "view": self.view,
            "threat": self.threat,
            "tod": self.clock.tod,
        }


def _sphere_deg(eye, centre, r: float) -> float:
    d = math.sqrt((centre[0] - eye[0]) ** 2 + (centre[1] - eye[1]) ** 2 + (centre[2] - eye[2]) ** 2)
    return 180.0 if d <= r else math.degrees(2.0 * math.asin(r / d))


FLY_MODE_ID = {m: i for i, m in enumerate(FLY_MODES)}
SPIDER_MODE_ID = {m: i for i, m in enumerate(SPIDER_MODES)}
BIRD_MODE_ID = {m: i for i, m in enumerate(BIRD_MODES)}


def state_from_row(row: np.ndarray) -> dict:
    """The HUD/scene state for a DVR frame (replay)."""
    flags = int(row[F["flags"]])
    fmode = FLY_MODES[int(row[F["fmode"]])]
    smode = SPIDER_MODES[int(row[F["smode"]])]
    bmode = BIRD_MODES[int(row[F["bmode"]])]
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
            "roll": float(row[F["froll"]]),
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
        "bird": {
            "p": [float(row[F["bx"]]), float(row[F["by"]]), float(row[F["bz"]])],
            "yaw": float(row[F["byaw"]]),
            "pitch": float(row[F["bpitch"]]),
            "roll": float(row[F["broll"]]),
            "flap": float(row[F["bflap"]]),
            "mode": bmode,
            "label": BIRD_LABEL.get(bmode, bmode),
        },
        "theta": float(row[F["theta"]]),
        "view": view,
        "threat": THREATS[int(row[F["threat"]])],
        "tod": float(row[F["tod"]]),
    }
