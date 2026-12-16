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
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from drosophila.world.arena import Arena


class History(deque):
    """(t, value) samples in time order. Its items are immutable, so a snapshot (deepcopy)
    copies only the container: a 600 ms history at 0.1 ms ticks is 6,000 items."""

    def __deepcopy__(self, memo):
        return History(self)


G = 9810.0e-6  # mm / ms^2
EYE_UP = 0.46  # eye above the body point (mm), as the NeuroMechFly standing pose
EYE_FWD = 0.83
BLIND_HALF_DEG = 30.0  # rear blind spot: |azimuth| > 150 deg is unseen
SPIDER_R = 4.0  # spider body (bounding sphere) radius, mm
SPIDER_Z = 4.0  # spider body centre height
SPIDER_Z_LOW = 2.5  # crouched or peeking under cover
SATED_MS = 6000.0  # after eating, the spider wanders without hunting
STALK_SPEED = 15.0e-3  # mm/ms, the spider creeping up on a fly it sees
SEARCH_MS = (4000.0, 8000.0)  # how long the spider circles a cover, peeking under (ms)
SEARCH_P_DAY = 0.5  # by day, chance a patrolling spider goes to search a cover (0.7 at night)
# Gate 2 strike profile (game levers; the brain is untouched). What the fly's encoder sees of a
# striking predator is its silhouette, not its body sphere: the spider's raised forelegs, the
# bird's spread wings. The silhouette radius grows from the body radius over the first part of
# the strike, and the r/v sliders are silhouette radius / approach speed (as M4's r/v). Once the
# silhouette reaches a brake angle on the eye, the predator slows for the grab and reaches
# contact a grab time later (the spider's final reach, the raptor's pre-strike flare), so the
# silhouette keeps growing slowly near the size the LPLC2 encoder responds to most (42 deg).
# Contact still uses the body sphere (spider) and the talons (bird).
SPIDER_LOOM_R, SPIDER_LEGS_MS = 8.0, 40.0  # silhouette radius (mm), time to raise the legs
BIRD_LOOM_R, BIRD_WINGS_MS = 14.0, 100.0  # silhouette radius (mm), time to spread the wings
SPIDER_BRAKE_DEG, BIRD_BRAKE_DEG = 35.0, 60.0  # silhouette size where the grab starts
SPIDER_GRAB_MS, BIRD_GRAB_MS = 100.0, 80.0  # from the brake angle to contact (0 = none)


def grab_speed(
    v: float, to_aim: float, loom_r: float, contact_r: float, brake_deg: float, grab_ms: float
) -> float:
    """Strike speed: full until the silhouette reaches brake_deg (seen from the aim), then the
    speed that covers the rest to contact in grab_ms."""
    d_brake = loom_r / math.sin(math.radians(brake_deg) / 2.0)
    if grab_ms <= 0.0 or not 0.0 < to_aim < d_brake:
        return v
    return min(v, max(d_brake - contact_r, 0.5) / grab_ms)


STRIKE_DIST = 40.0  # the stalking spider crouches to strike from this far (mm)
# strike timing: a spider in strike range holds still until the fly could see it, for up to
# this long, and the circling bird dives only then (0 = off); predators commit in view of prey
IN_VIEW_WAIT_MS = 1500.0


TTM_DELAY, TTM_TO_LIFTOFF = 0.71, 5.09  # ms (M4 calibration, ADR 0010)
TAKEOFF_SPEED, TAKEOFF_ELEV = 418.0e-3, math.radians(65.0)  # mm/ms, M4 body
FLIGHT_SPEED = 250.0e-3  # mm/ms, escape flight (game)
CRUISE_SPEED = 150.0e-3  # mm/ms, voluntary flight (game)
WALK_SPEED = 12.0e-3  # mm/ms
ALERT_DEG, CALM_DEG, EVADE_DEG = 11.0, 7.0, 15.0  # vigilance thresholds (scripted)
SHELTER_REST_MS = 800.0  # by day, a rest under cover after landing there (pacing)
RESPAWN_REST_MS = 800.0  # rest under cover after a respawn (pacing)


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
FLY_MODES = (
    "walk",
    "forage",
    "idle",
    "rest",
    "prep",
    "ballistic",
    "flight",
    "caught",
    "alert",
    "evade",
)


def fly_label(mode: str, escape: bool, hidden: bool, perched: bool) -> str:
    """Plain-English state, making clear when the real brain triggered the flight."""
    if mode in ("prep", "ballistic"):
        return "GF Escape Launch"
    if mode == "flight":
        return "GF Escape Flight" if escape else "Voluntary Flight"
    if mode == "alert":
        return "Alert \u2014 Watching Threat"
    if mode == "evade":
        return "Evading (non-GF)"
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
    waypoints: list = field(default_factory=list)  # unused (kept for older snapshots)
    path: np.ndarray | None = None  # flight: sampled smooth curve (n, 3)
    path_len: np.ndarray | None = None  # cumulative arc length along path
    path_s: float = 0.0  # distance flown along path
    roll: float = 0.0  # bank angle (rad), for the picture
    evading: bool = False  # a non-GF flit away from a threat
    threat: dict | None = None  # what the fly perceives this step (set by the world)
    alert_hist: History = field(default_factory=History)  # (t, theta) of the watched threat
    leg_phase: float = 0.0
    wings: float = 0.0  # 0 folded, 1 flying
    t_lift: float | None = None
    t_wings: float | None = None
    escape: bool = False  # this launch / flight was triggered by the brain (GF -> TTMn)
    escape_dir: float = 0.0
    timer: float = 0.0
    respawn_at: float | None = None
    caught_by: str = "spider"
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
        return self.mode in ("walk", "forage", "idle", "rest", "alert", "evade")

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
    def fly_to(self, goal, t: float, escape: bool = False, evading: bool = False) -> None:
        """Take off (or keep flying) towards goal along a smooth curve: a cubic Bezier that
        leaves along the current heading (or straight up from rest), arcs over whatever is in
        between with a sideways bow, and comes down onto the spot from above."""
        goal = np.asarray(goal, float).copy()
        p0 = self.p.copy()
        span = float(np.linalg.norm(goal[:2] - p0[:2]))
        lift = max(p0[2], goal[2]) + 6.0 + 0.12 * span
        fwd = self.v / max(float(np.linalg.norm(self.v)), 1e-9) if np.any(self.v) else None
        side = np.array([-(goal[1] - p0[1]), goal[0] - p0[0], 0.0]) / max(span, 1e-9)
        bow = float(self.rng.uniform(-0.35, 0.35)) * span
        p1 = (
            p0
            + (fwd * span * 0.35 if fwd is not None else np.zeros(3))
            + np.array([0, 0, lift - p0[2]])
        )
        p1 = p1 + side * bow + (goal - p0) * 0.2
        p2 = goal + np.array([0.0, 0.0, max(4.0, 0.5 * (lift - goal[2]))]) + side * bow * 0.4
        u = np.linspace(0.0, 1.0, 64)[:, None]
        curve = (
            ((1 - u) ** 3) * p0
            + 3 * ((1 - u) ** 2) * u * p1
            + 3 * (1 - u) * u**2 * p2
            + u**3 * goal
        )
        seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        self.path, self.path_len, self.path_s = curve, np.concatenate([[0.0], np.cumsum(seg)]), 0.0
        self.goal = goal
        self.escape = escape
        self.evading = evading
        self.set("flight", t)

    def _flight_step(self, t: float, dt: float, arena: Arena, is_day: bool) -> None:
        total = float(self.path_len[-1])
        vmax = FLIGHT_SPEED if self.escape else (CRUISE_SPEED * (1.3 if self.evading else 1.0))
        frac = self.path_s / max(total, 1e-9)
        # ease in (first 15 %), cruise, slow to a hover over the spot (last 25 %)
        k = min(1.0, 0.25 + frac / 0.15) * min(1.0, 0.12 + (1.0 - frac) / 0.25)
        self.path_s = min(total, self.path_s + vmax * k * dt)
        new = np.array([np.interp(self.path_s, self.path_len, self.path[:, i]) for i in range(3)])
        vel = (new - self.p) / max(dt, 1e-9)
        self.p = new
        if arena.in_rock(self.p):  # skim over a rock's dome, never through it
            self.p[2] = arena.surface_z(self.p + np.array([0.0, 0.0, 50.0])) + 0.05
        sp_h = math.hypot(vel[0], vel[1])
        if sp_h > 1e-4:
            new_yaw = math.atan2(vel[1], vel[0])
            yaw_rate = wrap(new_yaw - self.yaw) / max(dt, 1e-9)  # rad/ms
            self.yaw = new_yaw
            bank = math.atan2(sp_h * yaw_rate, G)  # coordinated turn: tan(roll) = v w / g
            self.roll += (max(-0.7, min(0.7, bank)) - self.roll) * min(1.0, dt / 60.0)
        self.v = vel
        self.pitch = -math.atan2(vel[2], sp_h + 1e-9)
        if self.path_s >= total - 1e-6:
            self.p = self.goal.copy()
            self.roll = 0.0
            self._land(t, arena, is_day)

    def _land(self, t: float, arena: Arena, is_day: bool) -> None:
        self.p[2] = arena.surface_z(self.p)
        self.v[:] = 0.0
        self.pitch = 0.0
        self.wings = 0.0
        self.path = None
        self.evading = False
        hidden = arena.sheltered(self.p)
        self.set("rest" if hidden or not is_day else "idle", t)
        self.timer = t + (SHELTER_REST_MS if hidden else float(self.rng.uniform(1500, 4000)))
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
        self.timer = t + RESPAWN_REST_MS
        self.respawn_at = None

    def step(self, t: float, dt: float, arena: Arena, is_day: bool, spider, bird=None) -> None:
        m = self.mode
        if m == "caught":
            self.wings = 0.0
            if self.caught_by == "bird" and bird is not None:
                self.p = bird.p - np.array([0.0, 0.0, 0.7 * BIRD_R])  # in the talons
            else:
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
            self._flight_step(t, dt, arena, is_day)
            return
        # grounded (or perched) behaviours
        self.wings = 0.0
        self.pitch = 0.0
        perched = self.p[2] > 0.5
        self.roll = 0.0
        # vigilance (scripted, not the GF): watch a visible threat, back off from a slow stalk
        th = self.threat["theta"] if self.threat else 0.0
        if m in ("walk", "forage", "idle") and th >= ALERT_DEG:
            self.set("alert", t)
            self.alert_hist = History([(t, th)])
            self.timer = t
            return
        if m == "alert":
            while self.alert_hist and t - self.alert_hist[0][0] > 600.0:  # t only grows
                self.alert_hist.popleft()
            self.alert_hist.append((t, th))
            if self.threat is not None:
                to = self.threat["pos"][:2] - self.p[:2]
                self.yaw += wrap(math.atan2(to[1], to[0]) - self.yaw) * min(1.0, dt / 250.0)
            if th >= CALM_DEG:
                self.timer = t  # last time the threat was clearly in view
            elif t - self.timer > 800.0:
                self.set("idle", t)
                self.timer = t + 500.0
                return
            growing = th - self.alert_hist[0][1] > 0.5
            if t - self.t_mode > 1500.0 and th >= EVADE_DEG and growing and self.threat:
                away = self.p[:2] - self.threat["pos"][:2]
                away = away / max(float(np.linalg.norm(away)), 1e-9)
                side = np.array([-away[1], away[0]]) * float(self.rng.choice([-1.0, 1.0]))
                if self.rng.random() < 0.5 and not perched:  # sidestep away on foot
                    g = self.p[:2] + 10.0 * away + 6.0 * side
                    self.goal = arena.free_ground([g[0], g[1], 0.0])
                    self.set("evade", t)
                    self._reset_stuck(t)
                else:  # flit a short hop away
                    g = self.p[:2] + float(self.rng.uniform(22, 32)) * away + 8.0 * side
                    self.fly_to(arena.free_ground([g[0], g[1], 0.0]), t, evading=True)
            return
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
        if m in ("walk", "evade"):
            to = self.goal[:2] - self.p[:2]
            dist = float(np.linalg.norm(to))
            if dist < 1.0:
                if m == "evade":  # backed off: stand and see
                    self.set("idle", t)
                    self.timer = t + 600.0
                    return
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
            step = WALK_SPEED * (1.7 if m == "evade" else 1.0) * dt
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


def _fly_sees(fly: Fly, centre, r: float, arena: Arena) -> bool:
    """Strike timing: the fly is on its feet (able to jump) and has the predator in clear
    view, at least 20 deg inside the edge of its rear blind spot."""
    if not fly.can_escape:
        return False
    d = np.asarray(centre) - fly.eye
    if abs(wrap(math.atan2(d[1], d[0]) - fly.yaw)) > math.radians(160.0 - BLIND_HALF_DEG):
        return False
    return seen_theta(fly.eye, fly.yaw, centre, r, arena)[1] == "visible"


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
    lunge_rv_ms: float = 12.0  # game slider: r/v of the lunge, v = SPIDER_LOOM_R / (r/v)
    loom_r: float = SPIDER_R  # radius of what the fly's eye sees (raised legs while striking)
    lunge_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    lunge_left: float = 0.0
    lost_since: float | None = None
    search_sid: tuple | None = None
    search_ang: float = 0.0
    search_until: float = 0.0
    _seen: bool = False
    _next_look: float = 0.0
    sated_until: float = 0.0
    in_range_since: float | None = None  # stalking: when the fly came within strike range
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(2))

    @property
    def centre(self) -> np.ndarray:
        # body lowered when peeking, about to strike, and in the pounce (which stays low, so
        # a spider seen under a cap's rim does not jump out of the fly's view)
        low = self.mode in ("search", "crouch", "lunge")
        return self.p + np.array([0.0, 0.0, SPIDER_Z_LOW if low else SPIDER_Z])

    @property
    def eye(self) -> np.ndarray:
        low = self.mode in ("search", "crouch")  # peeks low under cover
        return self.p + np.array(
            [3.0 * math.cos(self.yaw), 3.0 * math.sin(self.yaw), 2.0 if low else 6.0]
        )

    @property
    def lunge_speed(self) -> float:  # mm/ms
        return SPIDER_LOOM_R / self.lunge_rv_ms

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
        self.loom_r = SPIDER_R
        if m == "lunge":
            up = min(1.0, (t + dt - self.t_mode) / SPIDER_LEGS_MS)
            self.loom_r = SPIDER_R + (SPIDER_LOOM_R - SPIDER_R) * up
            to_aim = self.lunge_left - 15.0  # distance left to where the fly was
            v = grab_speed(
                self.lunge_speed,
                to_aim,
                self.loom_r,
                SPIDER_R + 1.2,
                SPIDER_BRAKE_DEG,
                SPIDER_GRAB_MS,
            )
            step = min(v * dt, self.lunge_left)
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
            if d < STRIKE_DIST:
                if self.in_range_since is None:
                    self.in_range_since = t
                waited = t - self.in_range_since
                if (
                    IN_VIEW_WAIT_MS <= 0.0
                    or waited >= IN_VIEW_WAIT_MS
                    or _fly_sees(fly, self.centre, SPIDER_R, arena)
                ):
                    self.in_range_since = None
                    self.set("crouch", t)
                return  # in range: hold still until the fly could see it (strike timing)
            self.in_range_since = None
            self._walk(fly.p, STALK_SPEED, dt, arena)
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
            has_cover = bool(arena.mushrooms or arena.ferns)
            if (
                has_cover
                and t >= self.sated_until
                and self.rng.random() < (0.7 if not is_day else SEARCH_P_DAY)
            ):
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
        self.search_until = t + float(self.rng.uniform(*SEARCH_MS))
        self.set("search", t)


def _cover_centre(arena: Arena, sid) -> np.ndarray:
    kind, i = sid
    o = arena.mushrooms[i] if kind == "m" else arena.ferns[i]
    return np.array([o.x, o.y, 0.0])


def _cover_radius(arena: Arena, sid) -> float:
    kind, i = sid
    return arena.mushrooms[i].cap_r if kind == "m" else arena.ferns[i].length


# ---- bird --------------------------------------------------------------------------------
BIRD_R = 8.0  # bird body (bounding sphere) radius, mm: what the fly's encoder sees
BIRD_MODES = ("away", "circle", "dive", "climb", "carry")
BIRD_LABEL = {
    "away": "Away",
    "circle": "Circling Overhead",
    "dive": "Diving",
    "climb": "Climbing Away",
    "carry": "Carrying Prey",
}
BIRD_ALT = 150.0  # circling altitude, mm
BIRD_FIRST_MS = 5000.0  # first visit (ms into the run)
BIRD_AWAY_MS = (5000.0, 10000.0)  # away between visits (uniform range, ms)
TALON_DROP, TALON_R = 0.7 * BIRD_R, 3.0  # talons below the body centre (as carried), reach (mm)


@dataclass
class Bird:
    """A stylised aerial predator: away for a while, then circles high over the clearing and
    now and then dives at an exposed fly. Caps and fern canopies block its view and its dive."""

    p: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 400.0]))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    mode: str = "away"
    t_mode: float = 0.0
    centre: np.ndarray = field(default_factory=lambda: np.zeros(2))
    radius: float = 80.0
    ang: float = 0.0
    next_visit: float = BIRD_FIRST_MS
    leave_at: float = 0.0
    dive_rv_ms: float = 12.0  # game slider: v = BIRD_LOOM_R / (r/v)
    loom_r: float = BIRD_R  # radius of what the fly's eye sees (spread wings while diving)
    aim: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dive_left: float = 0.0
    flap: float = 0.0  # wing phase
    _seen: bool = False
    _next_look: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(3))

    @property
    def body(self) -> np.ndarray:  # centre of the body sphere
        return self.p

    @property
    def dive_speed(self) -> float:  # mm/ms
        return BIRD_LOOM_R / self.dive_rv_ms

    @property
    def label(self) -> str:
        return BIRD_LABEL.get(self.mode, self.mode)

    @property
    def present(self) -> bool:
        return self.mode != "away"

    def set(self, mode: str, t: float) -> None:
        self.mode, self.t_mode = mode, t

    def sees(self, fly: Fly, arena: Arena) -> bool:
        if fly.mode == "caught" or arena.sheltered(fly.p):
            return False  # caps and leaves hide the fly from above (no peeking from the sky)
        return not arena.blocked(self.p, fly.p + np.array([0.0, 0.0, 0.6]))

    def swoop_now(self, t: float, fly: Fly) -> None:
        """Appear high in front of the fly (inside its field of view) and dive at once."""
        az = fly.yaw + float(self.rng.uniform(-0.6, 0.6))
        self.p = np.array(
            [fly.p[0] + 70.0 * math.cos(az), fly.p[1] + 70.0 * math.sin(az), fly.p[2] + 110.0]
        )
        self.leave_at = t + 15000.0
        self._start_dive(t, fly)

    def _start_dive(self, t: float, fly: Fly) -> None:
        self.aim = fly.p + np.array([0.0, 0.0, 0.6 + TALON_DROP])  # talons onto the fly
        d = self.aim - self.p
        dist = float(np.linalg.norm(d))
        self.v = d / max(dist, 1e-9) * self.dive_speed
        self.dive_left = dist + 25.0  # aims where the fly was, and carries on past it
        self.set("dive", t)

    def step(self, t: float, dt: float, fly: Fly, arena: Arena, is_day: bool) -> None:
        m = self.mode
        self.flap += dt * (0.03 if m in ("climb", "carry") else 0.008)
        if m == "away":
            self.p = np.array([0.0, 0.0, 400.0])
            if t >= self.next_visit and is_day:
                self.centre = fly.p[:2] * 0.5 + self.rng.uniform(-20, 20, 2)
                self.radius = float(self.rng.uniform(60, 95))
                self.ang = float(self.rng.uniform(0, 2 * math.pi))
                self.leave_at = t + float(self.rng.uniform(20000, 40000))
                self.set("circle", t)
            return
        if m == "circle":
            self.ang += 0.12 / self.radius * dt  # 120 mm/s around the circle
            target = np.array(
                [
                    self.centre[0] + self.radius * math.cos(self.ang),
                    self.centre[1] + self.radius * math.sin(self.ang),
                    BIRD_ALT,
                ]
            )
            self._glide_to(target, 0.12, dt)
            if t >= self.leave_at or not is_day:
                self.set("climb", t)
                return
            if t >= self._next_look:
                self._seen = self.sees(fly, arena)
                self._next_look = t + 25.0
                if (
                    self._seen
                    and fly.mode != "caught"
                    and self.rng.random() < 0.04
                    and (IN_VIEW_WAIT_MS <= 0 or _fly_sees(fly, self.p, BIRD_R, arena))
                ):
                    self._start_dive(t, fly)  # ~ one dive in 25 looks at an exposed fly
            return
        self.loom_r = BIRD_R
        if m == "dive":
            up = min(1.0, (t + dt - self.t_mode) / BIRD_WINGS_MS)
            self.loom_r = BIRD_R + (BIRD_LOOM_R - BIRD_R) * up
            to_aim = self.dive_left - 25.0  # straight at the aim, then 25 mm on past it
            v = grab_speed(
                self.dive_speed, to_aim, self.loom_r, TALON_R, BIRD_BRAKE_DEG, BIRD_GRAB_MS
            )
            step = min(v * dt, self.dive_left)
            nxt = self.p + self.v / max(float(np.linalg.norm(self.v)), 1e-9) * step
            if t >= self._next_look:
                self._next_look = t + 10.0
                if arena.blocked(nxt, self.aim) or arena.sheltered(fly.p):
                    self.set("climb", t)  # cover in the way: pull up
                    return
            self.p = nxt
            if self.p[2] < 3.0:  # never into the ground
                self.p[2] = 3.0
            self.dive_left -= step
            d = self.v / max(float(np.linalg.norm(self.v)), 1e-9)
            self.yaw = math.atan2(d[1], d[0])
            self.pitch = -math.asin(max(-1.0, min(1.0, d[2])))
            if self.dive_left <= 0:
                self.set("climb", t)
            return
        if m in ("climb", "carry"):
            up = np.array(
                [
                    self.p[0] + 40.0 * math.cos(self.yaw),
                    self.p[1] + 40.0 * math.sin(self.yaw),
                    BIRD_ALT + 60.0,
                ]
            )
            self._glide_to(up, 0.15, dt)
            if self.p[2] >= BIRD_ALT + 40.0:
                if m == "carry" or t >= self.leave_at or not is_day:
                    self.set("away", t)
                    self.next_visit = t + float(self.rng.uniform(*BIRD_AWAY_MS))
                else:
                    self.ang = math.atan2(self.p[1] - self.centre[1], self.p[0] - self.centre[0])
                    self.set("circle", t)

    def _glide_to(self, target, speed: float, dt: float) -> None:
        d = target - self.p
        dist = float(np.linalg.norm(d))
        want = d / max(dist, 1e-9) * speed
        old_yaw = self.yaw
        self.v = self.v + (want - self.v) * min(1.0, dt / 300.0)
        self.p = self.p + self.v * dt
        sp_h = math.hypot(self.v[0], self.v[1])
        if sp_h > 1e-4:
            self.yaw = math.atan2(self.v[1], self.v[0])
            rate = wrap(self.yaw - old_yaw) / max(dt, 1e-9)
            self.roll += (max(-0.8, min(0.8, math.atan2(sp_h * rate, G))) - self.roll) * min(
                1.0, dt / 200.0
            )
        self.pitch = -math.atan2(self.v[2], sp_h + 1e-9)


def bird_touching(fly: Fly, bird: Bird) -> bool:
    """The bird catches with its talons (the body may brush a fly that is already away)."""
    if bird.mode != "dive":
        return False
    (fx, fy, fz), (bx, by, bz) = fly.p.tolist(), bird.p.tolist()
    return math.dist((fx, fy, fz + 0.5), (bx, by, bz - TALON_DROP)) < TALON_R


def touching(fly: Fly, spider: Spider) -> bool:
    return float(np.linalg.norm(fly.p + [0, 0, 0.5] - spider.centre)) < SPIDER_R + 1.2
