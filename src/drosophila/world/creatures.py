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
SPIDER_Z_LOW = 2.5  # crouched or peeking under cover
SATED_MS = 25000.0  # after eating, the spider wanders without hunting

TTM_DELAY, TTM_TO_LIFTOFF = 0.71, 5.09  # ms (M4 calibration, ADR 0010)
TAKEOFF_SPEED, TAKEOFF_ELEV = 418.0e-3, math.radians(65.0)  # mm/ms, M4 body
FLIGHT_SPEED = 250.0e-3  # mm/ms, escape flight (game)
CRUISE_SPEED = 150.0e-3  # mm/ms, voluntary flight (game)
WALK_SPEED = 12.0e-3  # mm/ms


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


def fly_label(mode: str, escape: bool, hidden: bool, perched: bool) -> str:
    """Plain-English state, making clear when the real brain triggered the flight."""
    if mode in ("prep", "ballistic"):
        return "GF Escape Launch"
    if mode == "flight":
        return "GF Escape Flight" if escape else "Voluntary Flight"
    if mode == "rest":
        return "Hiding" if hidden else "Resting"
    if mode == "idle":
        return "Perched" if perched else "Resting"
    return {"walk": "Walking", "forage": "Foraging", "caught": "Caught"}.get(mode, mode)


@dataclass
class Fly:
    p: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    yaw: float = 0.0
    pitch: float = 0.0
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mode: str = "idle"
    t_mode: float = 0.0  # time the mode started
    goal: np.ndarray | None = None
    waypoints: list = field(default_factory=list)  # flight path (then goal)
    leg_phase: float = 0.0
    wings: float = 0.0  # 0 folded, 1 flying
    t_lift: float | None = None
    t_wings: float | None = None
    escape: bool = False  # this launch / flight was triggered by the brain (GF -> TTMn)
    escape_dir: float = 0.0
    timer: float = 0.0
    respawn_at: float | None = None
    stuck_t: float = 0.0
    stuck_p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    avoid_side: float = 1.0
    next_relocate: float = 0.0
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
        self.escape = True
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

    # flights -----------------------------------------------------------------------------
    def fly_to(self, goal, t: float, escape: bool = False) -> None:
        """Take off (or keep flying) towards goal, arcing over whatever is in between."""
        goal = np.asarray(goal, float).copy()
        mid = 0.5 * (self.p + goal)
        mid[2] = max(self.p[2], goal[2]) + 8.0 + 0.08 * float(np.linalg.norm(goal[:2] - self.p[:2]))
        above = goal + np.array([0.0, 0.0, 3.0])  # final descent straight down onto the spot
        self.waypoints = [mid, above, goal]
        self.goal = goal
        self.escape = escape
        self.set("flight", t)

    def _land(self, t: float, arena: Arena, is_day: bool) -> None:
        self.p[2] = arena.surface_z(self.p)
        self.v[:] = 0.0
        self.pitch = 0.0
        self.wings = 0.0
        self.waypoints = []
        hidden = arena.sheltered(self.p)
        self.set("rest" if hidden or not is_day else "idle", t)
        self.timer = t + (4000.0 if hidden else float(self.rng.uniform(1500, 4000)))
        self.escape = False
        self.stuck_t, self.stuck_p = t, self.p.copy()

    def respawn(self, t: float, arena: Arena, spider) -> None:
        """Back in the game under cover, away from the spider, never inside a rock."""
        spots = [s for s in arena.shelter_spots() if not arena.in_rock(s, margin=1.0)]
        far = [s for s in spots if np.linalg.norm(s[:2] - spider.p[:2]) > 40.0] or spots
        self.p = far[int(self.rng.integers(len(far)))].copy()
        self.v[:] = 0.0
        self.escape = False
        self.set("rest", t)
        self.timer = t + 3000.0
        self.respawn_at = None

    def step(self, t: float, dt: float, arena: Arena, is_day: bool, spider) -> None:
        m = self.mode
        if m == "caught":
            self.wings = 0.0
            self.p = spider.mouth()
            if self.respawn_at is not None and t >= self.respawn_at:
                self.respawn(t, arena, spider)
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
            if arena.in_rock(self.p):
                self.p[2] = arena.surface_z(self.p + np.array([0.0, 0.0, 50.0])) + 0.05
            ceil = arena.ceiling_z(self.p)
            if ceil is not None and self.p[2] > ceil - 0.6 and self.v[2] > 0:
                self.p[2] = ceil - 0.6  # bonk: a cap or a leaf overhead
                self.v[2] = -0.3 * self.v[2]
            self.pitch = -math.atan2(self.v[2], math.hypot(self.v[0], self.v[1]))
            if wings_on:
                self.wings = 1.0
                if t - self.t_wings > 60.0:  # straight wing-assisted climb first (M4), then fly
                    self.fly_to(_safe_goal(self, arena, spider), t, escape=True)
                    return
            if self.v[2] < 0 and self.p[2] <= arena.surface_z(self.p) + 0.06:
                self._land(t, arena, is_day)
            return
        if m == "flight":
            self.wings = 1.0
            target = self.waypoints[0] if self.waypoints else self.goal
            to = target - self.p
            dist = float(np.linalg.norm(to))
            if dist < (1.5 if len(self.waypoints) > 1 else 0.6):
                if len(self.waypoints) > 1:
                    self.waypoints.pop(0)
                    return
                self.p = self.goal.copy()
                self._land(t, arena, is_day)
                return
            vmax = FLIGHT_SPEED if self.escape else CRUISE_SPEED
            want = to / dist * vmax * min(1.0, dist / 6.0 + 0.3)
            self.v = self.v + (want - self.v) * min(1.0, dt / 25.0)
            self.p = self.p + self.v * dt
            if arena.in_rock(self.p):  # skim over a rock's dome, never through it
                self.p[2] = arena.surface_z(self.p + np.array([0.0, 0.0, 50.0])) + 0.05
            self.yaw = math.atan2(self.v[1], self.v[0])
            self.pitch = -math.atan2(self.v[2], math.hypot(self.v[0], self.v[1]) + 1e-9)
            return
        # grounded (or perched) behaviours
        self.wings = 0.0
        self.pitch = 0.0
        perched = self.p[2] > 0.5
        if m == "rest" and not is_day and not arena.sheltered(self.p):  # exposed at night
            spot = _nearest(arena.shelter_spots(), self.p)
            if perched:
                self.fly_to(spot, t)
                return
            self.goal = spot
            self.set("walk", t)
            self._reset_stuck(t)
            return
        if m == "rest":
            if is_day and t >= self.timer:
                self.set("idle", t)
                self.timer = t + 800.0
            elif not is_day and t >= self.next_relocate:  # restless at night: change shelter
                self.next_relocate = t + float(self.rng.uniform(25000, 45000))
                if self.next_relocate - t < 46000 and self.rng.random() < 0.5 and not perched:
                    spots = arena.shelter_spots()
                    here = arena.shelter_id(self.p)
                    others = [s for s in spots if arena.shelter_id(s) != here]
                    if others:
                        self.goal = others[int(self.rng.integers(len(others)))].copy()
                        self.set("walk", t)
                        self._reset_stuck(t)
            return
        if (
            not is_day
            and m in ("idle", "forage")
            or (not is_day and m == "walk" and not arena.sheltered(self.goal))
        ):
            spot = _nearest(arena.shelter_spots(), self.p)
            if perched:  # on a rock or a cap: fly down to cover
                self.fly_to(spot, t)
                return
            self.goal = spot
            self.set("walk", t)
            self._reset_stuck(t)
            m = "walk"
        if m == "idle":
            if t >= self.timer:
                r = self.rng.random()
                if perched or r < 0.35:  # voluntary flight: to a rock, a cap, or open ground
                    spots = arena.landing_spots()
                    kind, goal = spots[int(self.rng.integers(len(spots)))]
                    if perched or self.rng.random() < 0.3:
                        a = self.rng.uniform(0, 2 * math.pi)
                        rad = self.rng.uniform(0.2, 0.8) * arena.radius
                        goal = arena.free_ground([rad * math.cos(a), rad * math.sin(a), 0.0])
                    if np.linalg.norm(goal[:2] - self.p[:2]) > 5.0:
                        self.fly_to(goal, t)
                        return
                if r < 0.75 and arena.food:
                    f = arena.food[int(self.rng.integers(len(arena.food)))]
                    self.goal = arena.free_ground([f[0], f[1], 0.0])
                else:
                    a = self.rng.uniform(0, 2 * math.pi)
                    rad = self.rng.uniform(0, 0.8) * arena.radius
                    self.goal = arena.free_ground([rad * math.cos(a), rad * math.sin(a), 0.0])
                self.set("walk", t)
                self._reset_stuck(t)
            return
        if m == "forage":
            self.leg_phase += dt * 0.004
            if t >= self.timer:
                self.set("idle", t)
                self.timer = t + float(self.rng.uniform(300, 1500))
            return
        if m == "walk":
            to = self.goal[:2] - self.p[:2]
            dist = float(np.linalg.norm(to))
            if dist < 1.0:
                if arena.sheltered(self.p) or not is_day:
                    self.set("rest", t)
                    self.timer = t + 3000.0
                    self.next_relocate = t + float(self.rng.uniform(25000, 45000))
                else:
                    self.set("forage", t)
                    self.timer = t + float(self.rng.uniform(2000, 5000))
                return
            desired = self._steer(to / dist, arena)
            self.yaw += wrap(desired - self.yaw) * min(1.0, dt / 120.0)
            step = WALK_SPEED * dt
            self.p = self.p + np.array([math.cos(self.yaw) * step, math.sin(self.yaw) * step, 0.0])
            if arena.in_rock(self.p, margin=0.3):  # never walk into a rock
                self.p = arena.free_ground(self.p, margin=0.5)
            r = math.hypot(self.p[0], self.p[1])
            if r > arena.radius:
                self.p[:2] *= arena.radius / r
            self.leg_phase += step / 1.2  # one stride ~1.2 mm
            if t - self.stuck_t > 1500.0:  # no progress towards the goal for 1.5 s: fly clear
                if np.linalg.norm(self.stuck_p[:2] - self.goal[:2]) - dist < 1.5:
                    goal = self.goal if is_day else _nearest(arena.shelter_spots(), self.p)
                    self.fly_to(arena.free_ground(goal) if is_day else goal, t)
                    return
                self._reset_stuck(t)

    def _reset_stuck(self, t: float) -> None:
        self.stuck_t, self.stuck_p = t, self.p.copy()

    def _steer(self, goal_dir, arena: Arena) -> float:
        """Heading towards the goal that slides around rocks and stems instead of pushing
        straight into them (radial repulsion + a tangential term on the goal's side)."""
        d = np.array(goal_dir, float)
        for cx, cy, rx, ry in [(r.x, r.y, r.rx, r.ry) for r in arena.rocks] + [
            (m.x, m.y, m.stem_r, m.stem_r) for m in arena.mushrooms
        ]:
            ox, oy = self.p[0] - cx, self.p[1] - cy
            q = math.hypot(ox / (rx + 3.0), oy / (ry + 3.0))  # influence zone: 3 mm around
            if q >= 1.0:
                continue
            n = np.array([ox, oy]) / max(math.hypot(ox, oy), 1e-9)  # away from the obstacle
            if d @ n < 0:  # heading into it: slide along it, on the goal's side
                tang = np.array([-n[1], n[0]])
                side = math.copysign(1.0, tang @ d) if abs(tang @ d) > 0.05 else self.avoid_side
                self.avoid_side = side
                d = d + 2.0 * (1.0 - q) * (side * tang + 0.5 * n)
            else:
                d = d + 0.5 * (1.0 - q) * n
        return math.atan2(d[1], d[0])


def _nearest(points, p):
    return min(points, key=lambda q: float(np.linalg.norm(q[:2] - p[:2]))).copy()


def _safe_goal(fly: Fly, arena: Arena, spider) -> np.ndarray:
    """Cover (or a perch) near the fly and far from the spider, never inside a rock."""
    cands = arena.shelter_spots() + [s for _, s in arena.landing_spots()]
    sp = spider.p

    def score(q):
        return float(np.linalg.norm(q[:2] - fly.p[:2])) - 1.5 * float(
            np.linalg.norm(q[:2] - sp[:2])
        )

    return min(cands, key=score).copy()


# ---- spider ------------------------------------------------------------------------------
SPIDER_MODES = ("patrol", "stalk", "crouch", "lunge", "recover", "feed", "search")
SPIDER_LABEL = {
    "patrol": "Patrolling",
    "search": "Searching Cover",
    "stalk": "Stalking",
    "crouch": "Crouching to strike",
    "lunge": "Lunging",
    "recover": "Recovering",
    "feed": "Feeding",
}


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
    search_sid: tuple | None = None
    search_ang: float = 0.0
    search_until: float = 0.0
    _seen: bool = False
    _next_look: float = 0.0
    sated_until: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(2))

    @property
    def centre(self) -> np.ndarray:
        low = self.mode in ("search", "crouch")  # body lowered when peeking / about to strike
        return self.p + np.array([0.0, 0.0, SPIDER_Z_LOW if low else SPIDER_Z])

    @property
    def eye(self) -> np.ndarray:
        low = self.mode in ("search", "crouch")  # peeks low under cover
        return self.p + np.array(
            [3.0 * math.cos(self.yaw), 3.0 * math.sin(self.yaw), 2.0 if low else 6.0]
        )

    @property
    def lunge_speed(self) -> float:  # mm/ms
        return SPIDER_R / self.lunge_rv_ms

    @property
    def label(self) -> str:
        return SPIDER_LABEL.get(self.mode, self.mode)

    def mouth(self) -> np.ndarray:
        return self.p + np.array([5.0 * math.cos(self.yaw), 5.0 * math.sin(self.yaw), 2.0])

    def set(self, mode: str, t: float) -> None:
        self.mode, self.t_mode = mode, t

    def sees(self, fly: Fly, arena: Arena, is_day: bool) -> bool:
        """Within range and in line of sight (cover hides the fly unless the spider peeks in
        at the rim)."""
        if fly.mode == "caught":
            return False
        rng = 70.0 if is_day else 35.0
        d = float(np.linalg.norm(fly.p - self.p))
        return d < rng and not arena.blocked(self.eye, fly.p + np.array([0, 0, 0.6]))

    def attack_now(self, t: float, fly: Fly, arena: Arena) -> None:
        """Put the spider where it can see the fly, in front of it, and strike after a pause.
        A hidden fly: at the rim of its shelter, peeking in. Otherwise: 25-45 mm away in the
        fly's field of view with a clear line of sight (nearest fallback: straight ahead)."""
        sid = arena.shelter_id(fly.p)
        ahead = fly.p + 10.0 * np.array([math.cos(fly.yaw), math.sin(fly.yaw), 0.0])
        if sid is not None:
            q = arena.rim_point(sid, ahead)
        else:
            q = None
            for dist in (40.0, 32.0, 25.0):
                for _ in range(24):
                    az = fly.yaw + self.rng.uniform(-math.radians(110), math.radians(110))
                    c = fly.p[:2] + dist * np.array([math.cos(az), math.sin(az)])
                    cand = arena.free_ground([c[0], c[1], 0.0], margin=3.0)
                    if math.hypot(*cand[:2]) < arena.radius and not arena.blocked(
                        cand + [0, 0, SPIDER_Z], fly.eye
                    ):
                        q = cand
                        break
                if q is not None:
                    break
            if q is None:
                q = arena.free_ground(fly.p + 25.0 * (ahead - fly.p) / 10.0, margin=3.0)
        self.p = np.array([q[0], q[1], 0.0])
        self.yaw = math.atan2(fly.p[1] - q[1], fly.p[0] - q[0])
        self.sated_until = 0.0  # the button always means: hungry now
        self.set("crouch", t)

    def _walk(self, target, speed: float, dt: float, arena: Arena) -> float:
        to = target[:2] - self.p[:2]
        d = float(np.linalg.norm(to))
        desired = math.atan2(to[1], to[0])
        push = arena.obstacle_push(self.p, margin=4.0)
        if np.any(push):
            desired = math.atan2(math.sin(desired) + push[1], math.cos(desired) + push[0])
        self.yaw += wrap(desired - self.yaw) * min(1.0, dt / 250.0)
        step = speed * dt
        self.p[:2] += np.array([math.cos(self.yaw), math.sin(self.yaw)]) * step
        if arena.in_rock(self.p, margin=2.0):
            self.p = arena.free_ground(self.p, margin=3.0)
        self.leg_phase += step / 3.0
        return d

    def _pick_cover(self, fly: Fly, arena: Arena):
        covers = [("m", i) for i, m in enumerate(arena.mushrooms) if m.cap_z < 14.0]
        covers += [("f", i) for i in range(len(arena.ferns))]
        fsid = arena.shelter_id(fly.p)
        if fsid is not None and self.rng.random() < 0.6:  # the fly's cover, more often than not
            return fsid
        return covers[int(self.rng.integers(len(covers)))]

    def step(self, t: float, dt: float, fly: Fly, arena: Arena, is_day: bool) -> None:
        m = self.mode
        if t >= self._next_look:  # looks around every 25 ms
            self._seen = self.sees(fly, arena, is_day)
            self._next_look = t + 25.0
        sees = self._seen
        if m == "feed":
            if t - self.t_mode > 4000.0:
                self.set("recover", t)
                self.sated_until = t + SATED_MS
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
                if arena.in_rock(self.p, margin=1.0):
                    self.p = arena.free_ground(self.p, margin=3.0)
                self.set("recover", t)
            return
        if m == "stalk":
            if not sees:
                self.lost_since = self.lost_since if self.lost_since is not None else t
                if t - self.lost_since > 2000.0:  # lost it: search the nearest cover
                    self.search_sid = arena.shelter_id(fly.p) or self._pick_cover(fly, arena)
                    self._start_search(t, arena)
                return
            self.lost_since = None
            d = float(np.linalg.norm(fly.p[:2] - self.p[:2]))
            if d < 32.0:
                self.set("crouch", t)
                return
            self._walk(fly.p, 9.0e-3, dt, arena)
            return
        if sees and t >= self.sated_until:
            self.set("stalk", t)
            self.lost_since = None
            return
        if m == "search":
            if t > self.search_until:
                self.set("patrol", t)
                self.goal = None
                return
            # walk to the rim, then circle it, peeking under
            centre = _cover_centre(arena, self.search_sid)
            radius = _cover_radius(arena, self.search_sid) + 3.0
            self.search_ang += 0.6e-3 * dt  # rad/ms: a slow circle
            target = centre + radius * np.array(
                [math.cos(self.search_ang), math.sin(self.search_ang), 0.0]
            )
            self._walk(target, 14.0e-3, dt, arena)
            return
        # patrol (at night, or now and then by day, it searches cover instead)
        if self.goal is None or np.linalg.norm(self.goal[:2] - self.p[:2]) < 3.0:
            if t >= self.sated_until and self.rng.random() < (0.7 if not is_day else 0.25):
                self.search_sid = self._pick_cover(fly, arena)
                self._start_search(t, arena)
                return
            a = self.rng.uniform(0, 2 * math.pi)
            rad = self.rng.uniform(0.3, 0.9) * arena.radius
            self.goal = arena.free_ground([rad * math.cos(a), rad * math.sin(a), 0.0], margin=4.0)
        self._walk(self.goal, 18.0e-3, dt, arena)

    def _start_search(self, t: float, arena: Arena) -> None:
        c = _cover_centre(arena, self.search_sid)
        self.search_ang = math.atan2(self.p[1] - c[1], self.p[0] - c[0])
        self.search_until = t + float(self.rng.uniform(6000, 12000))
        self.set("search", t)


def _cover_centre(arena: Arena, sid) -> np.ndarray:
    kind, i = sid
    o = arena.mushrooms[i] if kind == "m" else arena.ferns[i]
    return np.array([o.x, o.y, 0.0])


def _cover_radius(arena: Arena, sid) -> float:
    kind, i = sid
    return arena.mushrooms[i].cap_r if kind == "m" else arena.ferns[i].length


def touching(fly: Fly, spider: Spider) -> bool:
    return float(np.linalg.norm(fly.p + [0, 0, 0.5] - spider.centre)) < SPIDER_R + 1.2
