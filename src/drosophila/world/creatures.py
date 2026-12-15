"""The fly's and the spider's bodies and behaviour (scripted), plus what the fly sees.

Only the escape reflex is the real brain: the GF -> TTMn / DLMn spikes of the frozen
connectome trigger the jump and the wing force. Everything else (walking, foraging, perching,
hiding at night, the spider's patrol / stalk / lunge) is a lightweight game controller.

Game rules (labelled in the HUD): the body is kinematic (no MuJoCo); the takeoff arc uses the
calibrated 418 mm/s at 65 deg but is turned away from the threat (standing in for the fly's
pre-takeoff postural aiming, Card & Dickinson 2008); every LC4/LPLC2 cell gets one shared rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from drosophila.world.arena import Arena

G = 9810.0e-6  # mm / ms^2
EYE_UP = 0.46  # eye above the body point (mm), as the NeuroMechFly standing pose
EYE_FWD = 0.83
BLIND_HALF_DEG = 30.0  # rear blind spot: |azimuth| > 150 deg is unseen
SPIDER_R = 4.0  # spider body (bounding sphere) radius, mm
SPIDER_Z = 4.0  # spider body centre height

TTM_DELAY, TTM_TO_LIFTOFF = 0.71, 5.09  # ms (M4 calibration, ADR 0010)
TAKEOFF_SPEED, TAKEOFF_ELEV = 418.0e-3, math.radians(65.0)  # mm/ms, M4 body
FLIGHT_SPEED = 250.0e-3  # mm/ms, game


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def seen_theta(eye, yaw: float, centre, r: float, arena: Arena) -> tuple[float, str]:
    """Angular size (deg) of the spider's body sphere seen from the fly's eye, and why it may
    be 0: 'blind' (rear blind spot), 'occluded' (line of sight blocked / sheltered)."""
    d = np.asarray(centre) - np.asarray(eye)
    dist = float(np.linalg.norm(d))
    if dist <= r:
        return 180.0, "touch"
    az = wrap(math.atan2(d[1], d[0]) - yaw)
    if abs(az) > math.radians(180.0 - BLIND_HALF_DEG):
        return 0.0, "blind"
    if arena.blocked(eye, centre):
        return 0.0, "occluded"
    return math.degrees(2.0 * math.asin(r / dist)), "visible"


# ---- fly ---------------------------------------------------------------------------------
FLY_MODES = ("walk", "forage", "idle", "rest", "prep", "ballistic", "flight", "caught")


@dataclass
class Fly:
    p: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    yaw: float = 0.0
    pitch: float = 0.0
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mode: str = "idle"
    t_mode: float = 0.0  # time the mode started
    goal: np.ndarray | None = None
    leg_phase: float = 0.0
    wings: float = 0.0  # 0 folded, 1 flying
    t_lift: float | None = None
    t_wings: float | None = None
    escape_dir: float = 0.0
    flight_t0: float = 0.0
    timer: float = 0.0
    respawn_at: float | None = None
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(1))

    @property
    def eye(self) -> np.ndarray:
        return self.p + np.array(
            [EYE_FWD * math.cos(self.yaw), EYE_FWD * math.sin(self.yaw), EYE_UP]
        )

    @property
    def can_escape(self) -> bool:
        return self.mode in ("walk", "forage", "idle", "rest")

    def set(self, mode: str, t: float) -> None:
        self.mode, self.t_mode = mode, t

    # escape, driven by the brain's motor spikes
    def ttm(self, t_spike: float, threat_xy) -> None:
        if not self.can_escape:
            return
        self.set("prep", t_spike)
        self.t_lift = t_spike + TTM_DELAY + TTM_TO_LIFTOFF
        if threat_xy is not None:
            away = math.atan2(self.p[1] - threat_xy[1], self.p[0] - threat_xy[0])
        else:
            away = self.yaw + math.pi  # the calibrated jump goes backward
        self.escape_dir = away
        self.t_wings = None

    def dlm(self, t_spike: float) -> None:
        if self.mode in ("prep", "ballistic") and self.t_wings is None:
            self.t_wings = t_spike + TTM_DELAY

    def step(self, t: float, dt: float, arena: Arena, is_day: bool, spider) -> None:
        m = self.mode
        if m == "caught":
            self.wings = 0.0
            self.p = spider.mouth()
            if self.respawn_at is not None and t >= self.respawn_at:
                spots = arena.shelter_spots()
                self.p = spots[int(self.rng.integers(len(spots)))].copy()
                self.set("rest", t)
                self.timer = t + 3000.0
                self.respawn_at = None
            return
        if m == "prep":
            self.leg_phase = min(1.0, (t - self.t_mode) / (TTM_DELAY + TTM_TO_LIFTOFF))
            if t >= self.t_lift:
                c = math.cos(TAKEOFF_ELEV)
                self.v = TAKEOFF_SPEED * np.array(
                    [
                        c * math.cos(self.escape_dir),
                        c * math.sin(self.escape_dir),
                        math.sin(TAKEOFF_ELEV),
                    ]
                )
                self.set("ballistic", t)
            return
        if m == "ballistic":
            wings_on = self.t_wings is not None and t >= self.t_wings
            if not wings_on:
                self.v[2] -= G * dt
            self.p = self.p + self.v * dt
            self.pitch = -math.atan2(self.v[2], math.hypot(self.v[0], self.v[1]))
            if wings_on:
                self.wings = 1.0
                if t - self.t_wings > 60.0:  # straight wing-assisted climb first (M4), then fly
                    self.goal = _safe_goal(self, arena, spider)
                    self.set("flight", t)
                    self.flight_t0 = t
            if self.p[2] <= 0.0 and self.v[2] < 0:
                self.p[2] = 0.0
                self.v[:] = 0.0
                self.pitch = 0.0
                self.wings = 0.0
                self.set("idle", t)
                self.timer = t + 1500.0
            return
        if m == "flight":
            self.wings = 1.0
            to = self.goal - self.p
            dist = float(np.linalg.norm(to))
            if dist < 0.6:
                self.p = self.goal.copy()
                self.v[:] = 0.0
                self.pitch = 0.0
                self.wings = 0.0
                hidden = arena.sheltered(self.p)
                self.set("rest" if hidden or not is_day else "idle", t)
                self.timer = t + (4000.0 if hidden else 2500.0)
                return
            want = to / dist * FLIGHT_SPEED * min(1.0, dist / 6.0 + 0.3)
            self.v = self.v + (want - self.v) * min(1.0, dt / 25.0)
            self.p = self.p + self.v * dt
            self.yaw = math.atan2(self.v[1], self.v[0])
            self.pitch = -math.atan2(self.v[2], math.hypot(self.v[0], self.v[1]) + 1e-9)
            return
        # grounded behaviours
        self.wings = 0.0
        self.pitch = 0.0
        if m == "rest":
            if is_day and t >= self.timer:
                self.set("idle", t)
                self.timer = t + 800.0
            return
        if not is_day and m != "rest":
            spot = _nearest(arena.shelter_spots(), self.p)
            if self.p[2] > 0.5:  # on a perch: fly down to cover
                self.goal = spot
                self.set("flight", t)
                return
            self.goal = spot
            if np.linalg.norm(spot[:2] - self.p[:2]) < 1.0:
                self.set("rest", t)
                return
            self.mode = "walk"
        if m == "idle":
            if t >= self.timer:
                r = self.rng.random()
                if r < 0.15 and self.p[2] < 0.5:  # voluntary flight to a perch
                    self.goal = arena.perches()[int(self.rng.integers(len(arena.perches())))].copy()
                    self.set("flight", t)
                elif self.p[2] > 0.5:  # leave the perch
                    a = self.rng.uniform(0, 2 * math.pi)
                    self.goal = np.array(
                        [self.p[0] + 20 * math.cos(a), self.p[1] + 20 * math.sin(a), 0.0]
                    )
                    self.set("flight", t)
                else:
                    if r < 0.6 and arena.food:
                        f = arena.food[int(self.rng.integers(len(arena.food)))]
                        self.goal = np.array([f[0], f[1], 0.0])
                    else:
                        a = self.rng.uniform(0, 2 * math.pi)
                        rad = self.rng.uniform(0, 0.8 * arena.radius)
                        self.goal = np.array([rad * math.cos(a), rad * math.sin(a), 0.0])
                    self.set("walk", t)
            return
        if m == "forage":
            self.leg_phase += dt * 0.004
            if t >= self.timer:
                self.set("idle", t)
                self.timer = t + float(self.rng.uniform(300, 1500))
            return
        if self.mode == "walk":
            to = self.goal[:2] - self.p[:2]
            dist = float(np.linalg.norm(to))
            if dist < 1.0:
                if is_day:
                    self.set("forage", t)
                    self.timer = t + float(self.rng.uniform(2000, 5000))
                else:
                    self.set("rest", t)
                return
            speed = 12.0e-3  # mm/ms
            desired = math.atan2(to[1], to[0])
            push = arena.obstacle_push(self.p)
            if np.any(push):
                desired = math.atan2(math.sin(desired) + push[1], math.cos(desired) + push[0])
            self.yaw += wrap(desired - self.yaw) * min(1.0, dt / 150.0)
            step = speed * dt
            self.p = self.p + np.array([math.cos(self.yaw) * step, math.sin(self.yaw) * step, 0.0])
            r = math.hypot(self.p[0], self.p[1])
            if r > arena.radius:
                self.p[:2] *= arena.radius / r
            self.leg_phase += step / 1.2  # one stride ~1.2 mm


def _nearest(points, p):
    return min(points, key=lambda q: float(np.linalg.norm(q[:2] - p[:2]))).copy()


def _safe_goal(fly: Fly, arena: Arena, spider) -> np.ndarray:
    """Nearest cover (or perch) that is far from the spider and roughly ahead of the flight."""
    cands = arena.shelter_spots() + arena.perches()
    sp = spider.p

    def score(q):
        return float(np.linalg.norm(q[:2] - fly.p[:2])) - 1.5 * float(
            np.linalg.norm(q[:2] - sp[:2])
        )

    return min(cands, key=score).copy()


# ---- spider ------------------------------------------------------------------------------
SPIDER_MODES = ("patrol", "stalk", "crouch", "lunge", "recover", "feed")


@dataclass
class Spider:
    p: np.ndarray = field(default_factory=lambda: np.array([80.0, 60.0, 0.0]))
    yaw: float = math.pi
    mode: str = "patrol"
    t_mode: float = 0.0
    goal: np.ndarray | None = None
    leg_phase: float = 0.0
    lunge_rv_ms: float = 30.0  # game slider: r/v of the lunge, v = SPIDER_R / (r/v)
    lunge_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    lunge_left: float = 0.0
    lost_since: float | None = None
    _seen: bool = False
    _next_look: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(2))

    @property
    def centre(self) -> np.ndarray:
        return self.p + np.array([0.0, 0.0, SPIDER_Z])

    @property
    def eye(self) -> np.ndarray:
        return self.p + np.array([3.0 * math.cos(self.yaw), 3.0 * math.sin(self.yaw), 6.0])

    @property
    def lunge_speed(self) -> float:  # mm/ms
        return SPIDER_R / self.lunge_rv_ms

    def mouth(self) -> np.ndarray:
        return self.p + np.array([5.0 * math.cos(self.yaw), 5.0 * math.sin(self.yaw), 2.0])

    def set(self, mode: str, t: float) -> None:
        self.mode, self.t_mode = mode, t

    def sees(self, fly: Fly, arena: Arena, is_day: bool) -> bool:
        if fly.mode in ("caught",) or arena.sheltered(fly.p):
            return False
        rng = 95.0 if is_day else 40.0
        d = float(np.linalg.norm(fly.p - self.p))
        return d < rng and not arena.blocked(self.eye, fly.p + np.array([0, 0, 0.6]))

    def attack_now(self, t: float, fly: Fly, arena: Arena) -> None:
        """Teleport to 40 mm from the fly, inside its field of view, and lunge after a pause."""
        for _ in range(40):
            az = fly.yaw + self.rng.uniform(-math.radians(110), math.radians(110))
            p = fly.p[:2] + 40.0 * np.array([math.cos(az), math.sin(az)])
            q = np.array([p[0], p[1], 0.0])
            if math.hypot(*p) < arena.radius and not arena.blocked(q + [0, 0, SPIDER_Z], fly.eye):
                break
        self.p = q
        self.yaw = math.atan2(fly.p[1] - q[1], fly.p[0] - q[0])
        self.set("crouch", t)

    def step(self, t: float, dt: float, fly: Fly, arena: Arena, is_day: bool) -> None:
        m = self.mode
        if t >= self._next_look:  # looks around every 25 ms
            self._seen = self.sees(fly, arena, is_day)
            self._next_look = t + 25.0
        sees = self._seen
        if m == "feed":
            if t - self.t_mode > 2500.0:
                self.set("recover", t)
            return
        if m == "recover":
            if t - self.t_mode > 2500.0:
                self.set("patrol", t)
                self.goal = None
            return
        if m == "crouch":
            to = fly.p[:2] - self.p[:2]
            self.yaw = math.atan2(to[1], to[0])
            if t - self.t_mode > 350.0:
                d = float(np.linalg.norm(to))
                self.lunge_dir = to / max(d, 1e-9)
                self.lunge_left = d + 15.0  # aims at where the fly was, then carries on
                self.set("lunge", t)
            return
        if m == "lunge":
            step = min(self.lunge_speed * dt, self.lunge_left)
            self.p[:2] += self.lunge_dir * step
            self.lunge_left -= step
            self.leg_phase += step / 3.0
            if self.lunge_left <= 0:
                self.set("recover", t)
            return
        if m == "stalk":
            if not sees:
                self.lost_since = self.lost_since if self.lost_since is not None else t
                if t - self.lost_since > 2000.0:
                    self.set("patrol", t)
                    self.goal = None
                return
            self.lost_since = None
            to = fly.p[:2] - self.p[:2]
            d = float(np.linalg.norm(to))
            self.yaw += wrap(math.atan2(to[1], to[0]) - self.yaw) * min(1.0, dt / 200.0)
            if d < 32.0:
                self.set("crouch", t)
                return
            step = 9.0e-3 * dt
            self.p[:2] += np.array([math.cos(self.yaw), math.sin(self.yaw)]) * step
            self.leg_phase += step / 3.0
            return
        # patrol
        if sees:
            self.set("stalk", t)
            self.lost_since = None
            return
        if self.goal is None or np.linalg.norm(self.goal[:2] - self.p[:2]) < 3.0:
            a = self.rng.uniform(0, 2 * math.pi)
            rad = self.rng.uniform(0.3, 0.9) * arena.radius
            self.goal = np.array([rad * math.cos(a), rad * math.sin(a), 0.0])
        to = self.goal[:2] - self.p[:2]
        desired = math.atan2(to[1], to[0])
        push = arena.obstacle_push(self.p, margin=4.0)
        if np.any(push):
            desired = math.atan2(math.sin(desired) + push[1], math.cos(desired) + push[0])
        self.yaw += wrap(desired - self.yaw) * min(1.0, dt / 300.0)
        step = 18.0e-3 * dt
        self.p[:2] += np.array([math.cos(self.yaw), math.sin(self.yaw)]) * step
        self.leg_phase += step / 3.0


def touching(fly: Fly, spider: Spider) -> bool:
    return float(np.linalg.norm(fly.p + [0, 0, 0.5] - spider.centre)) < SPIDER_R + 1.2
