"""The fly's and the spider's bodies and behaviour (scripted), plus what the fly sees.

Only the escape reflex is the real brain: the GF -> TTMn / DLMn spikes of the frozen
connectome trigger the jump and the wing force. Everything else (walking, foraging, perching,
hiding at night, the spider's patrol / stalk / lunge) is a lightweight game controller.

Game rules (labelled in the HUD): the body is kinematic (no MuJoCo); the takeoff arc uses the
calibrated 418 mm/s, turned away from the threat (standing in for the fly's pre-takeoff postural
aiming, Card & Dickinson 2008) with a scatter in azimuth and elevation around it (assumed spread,
biased clear of nearby props); every LC4/LPLC2 cell gets one shared rate.

Gate 2.5 motion (game controllers, not the brain): flights are straight legs joined by rapid yaw
saccades, with hover pauses, micro-turbulence, varied speed and height, landing aborts and
mid-flight changes of destination. After the DLMn wing onset an escape becomes a panicked burst
of jinks before the fly darts to a varied destination. The fly and the bird have solid bodies:
they are steered round the props and pushed out of them (arena.py colliders).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from drosophila.world.arena import FERN_STALK_R, Arena, Fern, leaf_z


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
# launch scatter around the away direction (assumed spread, game): azimuth sd, max; elevation sd
LAUNCH_AZ_SD, LAUNCH_AZ_MAX = math.radians(30.0), math.radians(75.0)
LAUNCH_EL_SD, LAUNCH_EL_RANGE = math.radians(8.0), (math.radians(45.0), math.radians(80.0))
WALK_SPEED = 12.0e-3  # mm/ms
FLY_R = 0.45  # the fly's solid body: a sphere this big, its centre this far above the feet (mm)
# Gate 2.5 flight controller (game). Speeds mm/ms, times ms, angles deg.
CRUISE = (0.09, 0.22)  # voluntary leg speeds
ESCAPE_CRUISE = (0.25, 0.38)  # after the panic burst
PANIC_SPEED = (0.28, 0.42)
LEG_MS = (90.0, 320.0)  # straight flight between saccades
SACC_MS, SACC_DEG = (40.0, 60.0), (30.0, 90.0)  # voluntary yaw saccades
JINK_MS, JINK_DEG = (25.0, 45.0), (50.0, 120.0)  # panic jinks
JINK_GAP_MS = (25.0, 70.0)
PANIC_MS = (400.0, 1000.0)
HOVER_MS, HOVER_P = (150.0, 450.0), 0.12
LIFT_MS = (90.0, 170.0)  # takeoff climb from rest
APPROACH_MM = 10.0  # final approach: brake and home in on the landing spot
ABORT_P, RETARGET_P = 0.2, 0.06  # landing aborts, mid-flight changes of destination (per leg)
STUCK_WALK_MS, STUCK_MM = 800.0, 1.0  # < 1 mm net progress in 0.8 s on foot: take off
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
    route: list = field(default_factory=list)  # flight: waypoints (cover exit / entry), goal last
    fstate: str = ""  # flight phase: lift, leg, saccade, hover, panic, land
    f_until: float = 0.0  # end of the current leg / hover / lift / jink gap
    sac_from: float = 0.0  # saccade: start yaw, amplitude (rad), start time, duration (ms)
    sac_amp: float = 0.0
    sac_t0: float = 0.0
    sac_ms: float = 50.0
    spin: float = 0.0  # panic corkscrew yaw rate (rad/ms), 0 = none
    spd: float = 0.0  # flight speed now / wanted (mm/ms)
    spd_tgt: float = 0.0
    hdg: float = 0.0  # direction of travel (follows the body yaw after a saccade)
    cruise_alt: float = 6.0
    alt_min: float = 0.0  # climb over something ahead, until alt_min_until
    alt_min_until: float = 0.0
    jit: np.ndarray = field(default_factory=lambda: np.zeros(3))  # micro-turbulence (OU)
    panic_until: float = 0.0
    panic_t0: float = 0.0
    weave: tuple = (0.0, 0.0, 0.0)  # panic weave: amplitude (mm/ms), angular freq (rad/ms), phase
    aborts: int = 0
    approach_done: bool = False
    next_probe: float = 0.0
    fl_anchor: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fl_anchor_t: float = 0.0
    exiting: bool = False  # route[0] is a cover-exit waypoint added in flight
    goal_covered: bool = False  # the landing spot is under a cap or a fern blade
    escape_elev: float = TAKEOFF_ELEV
    dest_kind: str = ""
    panic_log: list = field(default_factory=list)  # (panic ms, destination kind), for audits
    fstats: dict = field(default_factory=dict)  # counters for audits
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
    def ttm(self, t_spike: float, threat_xy, arena: Arena | None = None) -> None:
        """TTMn spike (the real brain): the jump. Its timing is the brain's; its direction is
        away from the threat with a scatter (a few draws, the first whose arc clears the props)."""
        if not self.can_escape:
            return
        self.set("prep", t_spike)
        self.escape = True
        self.t_lift = t_spike + TTM_DELAY + TTM_TO_LIFTOFF
        if threat_xy is not None:
            away = math.atan2(self.p[1] - threat_xy[1], self.p[0] - threat_xy[0])
        else:
            away = self.yaw + math.pi  # the calibrated jump goes backward
        best, best_hits = (away, TAKEOFF_ELEV), None
        for _ in range(8):
            daz = max(-LAUNCH_AZ_MAX, min(LAUNCH_AZ_MAX, float(self.rng.normal(0, LAUNCH_AZ_SD))))
            el = TAKEOFF_ELEV + float(self.rng.normal(0, LAUNCH_EL_SD))
            el = max(LAUNCH_EL_RANGE[0], min(LAUNCH_EL_RANGE[1], el))
            hits = _arc_hits(self.p, away + daz, el, arena) if arena is not None else 0
            if best_hits is None or hits < best_hits:
                best, best_hits = (away + daz, el), hits
            if hits == 0:
                break
        self.escape_dir, self.escape_elev = wrap(best[0]), best[1]
        self.t_wings = None

    def dlm(self, t_spike: float) -> None:
        if self.mode in ("prep", "ballistic") and self.t_wings is None:
            self.t_wings = t_spike + TTM_DELAY

    # flights (Gate 2.5: saccadic, game controller) ------------------------------------------
    def _count(self, key: str) -> None:
        self.fstats[key] = self.fstats.get(key, 0) + 1

    def _u(self, lo_hi) -> float:
        return float(self.rng.uniform(lo_hi[0], lo_hi[1]))

    def fly_to(
        self, goal, t: float, arena: Arena | None = None, escape: bool = False, evading=False
    ) -> None:
        """Take off (or keep flying) towards goal. The flight is straight legs joined by rapid
        yaw saccades (see _flight_step); a goal under a cap or a fern blade is entered low from
        its rim, and a fly under cover first flies out at its rim."""
        goal = np.asarray(goal, float).copy()
        self.goal = goal
        self.escape, self.evading = escape, evading
        self.route = _route_to(self.p, goal, arena) if arena is not None else [goal]
        self.aborts, self.approach_done = 0, False
        under = arena is not None and _cover_over(arena, self.p) is not None
        self.goal_covered = arena is not None and _cover_over(arena, goal) is not None
        self.exiting = under and len(self.route) > 1
        if self.mode == "flight":
            self.fstate, self.f_until = "leg", t
            return
        self.set("flight", t)
        self.spd, self.hdg, self.spin = 0.0, self.yaw, 0.0
        self.jit = np.zeros(3)
        self.fl_anchor, self.fl_anchor_t = self.p.copy(), t
        self.fstate, self.f_until = "lift", t + self._u(LIFT_MS)
        self.cruise_alt = self.p[2] + self._u((3.0, 6.0))
        self.alt_min_until = 0.0
        self._count("takeoffs")

    def _start_panic(self, t: float) -> None:
        """DLMn has engaged the wings: a panicked burst of jinks, corkscrews, weave and sudden
        climbs or skims (biased away from the threat) before darting to a destination."""
        self.set("flight", t)
        self.fstate = "panic"
        self.panic_t0, self.panic_until = t, t + self._u(PANIC_MS)
        self.spd = math.hypot(self.v[0], self.v[1])
        self.hdg = math.atan2(self.v[1], self.v[0]) if self.spd > 1e-6 else self.escape_dir
        self.spd_tgt = self._u(PANIC_SPEED)
        self.weave = (
            self._u((0.04, 0.08)),
            2.0 * math.pi * self._u((8.0, 14.0)) / 1000.0,
            self._u((0.0, 2.0 * math.pi)),
        )
        self.cruise_alt = self.p[2] + self._u((3.0, 12.0))
        self.route, self.spin = [], 0.0
        self.jit = np.zeros(3)
        self.fl_anchor, self.fl_anchor_t = self.p.copy(), t
        self._saccade(t, wrap(self.hdg - self.yaw), 40.0)  # the body swings round to the flight
        self.f_until = t + 40.0
        self._count("panics")

    def _saccade(self, t: float, amp: float, ms: float) -> None:
        self.sac_from, self.sac_amp, self.sac_t0, self.sac_ms = self.yaw, amp, t, ms
        if abs(amp) >= math.radians(30.0):
            self._count("saccades")

    def _next_leg(self, t, arena: Arena, is_day: bool, tgt, dh: float, final: bool) -> None:
        """End of a leg (or hover / lift): hover, saccade towards the target (or explore), or
        change destination; then a new straight leg at a new speed and height."""
        calm = not self.escape and not self.evading
        if calm and is_day and final and dh > 25.0 and self.rng.random() < RETARGET_P:
            self._count("retargets")
            self.fly_to(_voluntary_goal(self, arena), t, arena)
            tgt = self.route[0]
            final = len(self.route) <= 1
            dh = math.hypot(tgt[0] - self.p[0], tgt[1] - self.p[1])
        if calm and self.fstate == "leg" and dh > 6.0 and self.rng.random() < HOVER_P:
            self.fstate, self.f_until, self.spd_tgt = "hover", t + self._u(HOVER_MS), 0.0
            self._count("hovers")
            return
        want = math.atan2(tgt[1] - self.p[1], tgt[0] - self.p[0]) + float(
            self.rng.normal(0.0, math.radians(10.0))
        )
        err = wrap(want - self.yaw)
        sac = 0.0
        if abs(err) > math.radians(20.0):
            sac = math.copysign(min(max(abs(err), math.radians(30.0)), math.radians(90.0)), err)
        elif dh > 25.0 and self.rng.random() < 0.25:  # exploratory saccade
            sac = float(self.rng.choice([-1.0, 1.0])) * math.radians(self._u((30.0, 60.0)))
        if sac:
            self._saccade(t, sac, self._u(SACC_MS))
        self.fstate = "leg"
        speeds = ESCAPE_CRUISE if self.escape else CRUISE
        self.spd_tgt = self._u(speeds) * (1.3 if self.evading else 1.0)
        leg = self._u(LEG_MS)
        if final:
            leg = min(leg, max(60.0, 0.7 * dh / max(self.spd_tgt, 0.05)))
        self.f_until = t + (self.sac_ms if sac else 0.0) + leg
        self.cruise_alt = min(max(max(self.p[2], tgt[2]) + self._u((-3.0, 8.0)), 2.5), 40.0)

    def _flight_step(self, t, dt, arena: Arena, is_day: bool, spider=None, bird=None) -> None:
        if self.fstate == "panic" and t >= self.panic_until:
            dest, kind = _escape_destination(self, arena, spider, bird)
            self.panic_log.append((t - self.panic_t0, kind))
            del self.panic_log[:-20]
            self.dest_kind, self.spin = kind, 0.0
            self.fly_to(dest, t, arena, escape=True)
        panic = self.fstate == "panic"
        tgt = self.route[0] if self.route else self.p
        final = len(self.route) <= 1
        dh = math.hypot(tgt[0] - self.p[0], tgt[1] - self.p[1])
        if not panic and not final and dh < 3.0 and abs(tgt[2] - self.p[2]) < 1.5:
            self.route.pop(0)  # waypoint passed (a cover's rim)
            self.exiting = False
            tgt, final = self.route[0], len(self.route) <= 1
            dh = math.hypot(tgt[0] - self.p[0], tgt[1] - self.p[1])
        low = abs(self.p[2] - tgt[2]) < 4.0
        if not panic and final and self.fstate not in ("lift", "land") and dh < 1.5 and low:
            self.fstate, self.f_until = "land", t + 1500.0
        if self.fstate == "land":
            self._land_step(t, dt, arena, is_day)
            return
        if not panic and final and self.fstate != "lift":
            if dh > 15.0:
                self.approach_done = False
            elif dh < 8.0 and not self.approach_done:  # final approach: maybe abort the landing
                self.approach_done = True
                calm = not self.escape and not self.evading
                if calm and is_day and self.aborts < 2 and self.rng.random() < ABORT_P:
                    self.aborts += 1
                    self._count("aborts")
                    self.alt_min, self.alt_min_until = self.p[2] + self._u((5.0, 10.0)), t + 450
                    side = float(self.rng.choice([-1.0, 1.0]))
                    self._saccade(t, side * math.radians(self._u((60.0, 90.0))), self._u(SACC_MS))
                    self.fstate, self.f_until = "leg", t + self.sac_ms + self._u(LEG_MS)
                    if self.rng.random() < 0.5:
                        self._count("retargets")
                        self.fly_to(_voluntary_goal(self, arena), t, arena)
                        self.f_until = t + self.sac_ms + self._u(LEG_MS)
                        tgt, final = self.route[0], len(self.route) <= 1
                        dh = math.hypot(tgt[0] - self.p[0], tgt[1] - self.p[1])
        sac_on = t < self.sac_t0 + self.sac_ms
        st = self.fstate
        if panic:
            if t >= self.f_until and not sac_on:
                self._jink(t)
                sac_on = t < self.sac_t0 + self.sac_ms
        elif st in ("lift", "hover") and t >= self.f_until:
            self._next_leg(t, arena, is_day, tgt, dh, final)
            sac_on = t < self.sac_t0 + self.sac_ms
        elif st == "leg" and not sac_on:
            err = wrap(math.atan2(tgt[1] - self.p[1], tgt[0] - self.p[0]) - self.yaw)
            near = dh < APPROACH_MM  # home in on a rim waypoint or the spot: no more saccades
            self.yaw = wrap(self.yaw + err * min(1.0, dt / (60.0 if near else 500.0)))
            if not near and (t >= self.f_until or abs(err) > math.radians(75.0)):
                self._next_leg(t, arena, is_day, tgt, dh, final)
                sac_on = t < self.sac_t0 + self.sac_ms
        tgt = self.route[0] if self.route else self.p
        final = len(self.route) <= 1
        dh = math.hypot(tgt[0] - self.p[0], tgt[1] - self.p[1])
        yaw0 = self.yaw
        if sac_on:  # rapid yaw saccade: smooth step of the body yaw over sac_ms
            k = min(1.0, (t + dt - self.sac_t0) / self.sac_ms)
            self.yaw = wrap(self.sac_from + self.sac_amp * k * k * (3.0 - 2.0 * k))
        if self.spin and t < self.f_until:
            self.yaw = wrap(self.yaw + self.spin * dt)
        elif self.spin:
            self.spin = 0.0
        self.hdg = wrap(self.hdg + wrap(self.yaw - self.hdg) * min(1.0, dt / 18.0))
        # speed and height
        s_t = self.spd_tgt * (0.75 if sac_on else 1.0)
        if self.fstate in ("lift", "hover"):
            s_t = 0.0 if self.fstate == "hover" else 0.02
        approach = not panic and bool(self.route) and dh < APPROACH_MM and self.fstate == "leg"
        if approach:  # brake onto the spot, slow down through a rim waypoint
            s_t = min(s_t, (0.015 + 0.012 * dh) if final else (0.05 + 0.015 * dh))
        self.spd += (s_t - self.spd) * min(1.0, dt / 35.0)
        if panic or not self.route:
            alt = self.cruise_alt
        else:
            alt = min(self.cruise_alt, tgt[2] + 0.6 * dh)
            if final:
                alt = max(alt, tgt[2] + 0.8)
                if self.goal_covered:  # into cover: stay low under the cap or the blade
                    alt = min(alt, tgt[2] + 1.0)
        if self.fstate == "lift":
            alt = max(alt, self.p[2] + 3.0)
        if t < self.alt_min_until and not (final and dh < 4.0 and not panic):
            alt = max(alt, self.alt_min)
        alt = max(alt, 1.0)
        ceil = arena.ceiling_z(self.p)
        if ceil is not None:
            alt = min(alt, ceil - 1.0)
        vz = max(-0.12, min(0.12, (alt - self.p[2]) / 60.0))
        # micro-turbulence: an Ornstein-Uhlenbeck drift on the velocity (stronger in a panic)
        amp = (3.0 if panic else min(1.0, dh / APPROACH_MM) if approach else 1.0) * 0.0027
        amp *= math.sqrt(dt)
        self.jit = self.jit * max(0.0, 1.0 - dt / 40.0) + amp * self.rng.normal(size=3) * (
            1.0,
            1.0,
            0.7,
        )
        if approach:  # brake and home straight in (the body turns to face the spot)
            self.hdg = math.atan2(tgt[1] - self.p[1], tgt[0] - self.p[0])
        v = np.array([self.spd * math.cos(self.hdg), self.spd * math.sin(self.hdg), vz]) + self.jit
        if panic:  # high-frequency weave across the flight direction
            a, w, ph = self.weave
            lat = a * math.sin(w * (t - self.panic_t0) + ph)
            v[0] -= lat * math.sin(self.hdg)
            v[1] += lat * math.cos(self.hdg)
        prev = self.p
        self.p = self.p + v * dt
        if t >= self.next_probe:
            self.next_probe = t + 4.0
            self._probe(t, arena, bool(self.route) and not panic, dh, sac_on)
            if self.route and not self.exiting and self.fstate != "land":
                cov = _cover_over(arena, self.p)  # drifted under a cover the target is not under
                gcov = _cover_over(arena, self.route[0])
                if cov is not None and gcov is not cov:
                    self.route.insert(0, _exit_portal(arena, cov, self.p, self.route[-1]))
                    self.exiting = True
                elif gcov is not None and cov is None and self.p[2] > self.route[0][2] + 3.0:
                    # above the cover it means to get under (on the cap or the blade): go round
                    # to the rim and in low
                    self.route.insert(0, _cover_portal(arena, gcov, self.p))
                    self.exiting = True
        if self._collide(arena, prev) is not None:
            self._count("contacts")
        rr = math.hypot(self.p[0], self.p[1])
        if rr > arena.radius - 3.0:  # the clearing's edge: back in, turning towards the middle
            self.p[:2] *= (arena.radius - 3.0) / rr
            if not sac_on:
                back = wrap(math.atan2(-self.p[1], -self.p[0]) - self.yaw)
                self._saccade(t, math.copysign(min(abs(back), math.radians(90.0)), back), 50.0)
        self.p[2] = max(self.p[2], 0.3)
        # pose: coordinated-turn bank from the yaw rate, pitch from the climb
        rate = wrap(self.yaw - yaw0) / max(dt, 1e-9)
        bank = max(-0.7, min(0.7, math.atan2(self.spd * rate, G)))
        self.roll += (bank - self.roll) * min(1.0, dt / 15.0)
        self.v = (self.p - prev) / max(dt, 1e-9)
        sp_h = math.hypot(self.v[0], self.v[1])
        self.pitch = max(-0.6, min(0.6, -math.atan2(self.v[2], max(sp_h, 0.05))))
        # stalled in the air (pressed against something): climb and turn away
        if self.fstate != "hover" and t - self.fl_anchor_t > 800.0:
            if float(np.linalg.norm(self.p - self.fl_anchor)) < 1.0:
                self._count("unstick_flight")
                self.alt_min, self.alt_min_until = self.p[2] + 6.0, t + 500.0
                side = float(self.rng.choice([-1.0, 1.0]))
                self._saccade(t, side * math.radians(self._u((60.0, 90.0))), 50.0)
            self.fl_anchor, self.fl_anchor_t = self.p.copy(), t

    def _jink(self, t: float) -> None:
        """One move of the panic burst: a sharp jink or a corkscrew, maybe a sudden climb or a
        dive to skim low; mostly turning away from the threat."""
        if self.rng.random() < 0.2:
            self.spin = float(self.rng.choice([-1.0, 1.0])) * self._u((0.008, 0.014))
            self.f_until = t + self._u((120.0, 220.0))
            self.cruise_alt = self.p[2] + self._u((4.0, 10.0))
            self._count("corkscrews")
        else:
            amp = math.radians(self._u(JINK_DEG))
            score = [math.cos(wrap(self.yaw + s * amp - self.escape_dir)) for s in (-1.0, 1.0)]
            s = (-1.0, 1.0)[int(score[1] > score[0])]
            if self.rng.random() > 0.7:
                s = -s
            self._saccade(t, s * amp, self._u(JINK_MS))
            self.f_until = t + self.sac_ms + self._u(JINK_GAP_MS)
            self._count("jinks")
        r = self.rng.random()
        if r < 0.35:
            self.cruise_alt = self.p[2] + self._u((5.0, 14.0))
        elif r < 0.6:
            self.cruise_alt = self._u((1.5, 3.0))
        self.cruise_alt = min(self.cruise_alt, 45.0)
        self.spd_tgt = self._u(PANIC_SPEED)

    def _probe(self, t: float, arena: Arena, homing: bool, dh: float, sac_on: bool) -> None:
        """Look ahead along the flight: climb over a rock or a cap's top, turn away from a stem,
        a stalk, a blade or a cap's side (a fresh saccade). Nothing beyond the target counts
        (a landing spot, or a cover's rim waypoint next to its cap)."""
        if self.spd < 0.03:
            return
        d = np.array([math.cos(self.hdg), math.sin(self.hdg), 0.0])
        for ahead in (2.5, 6.0):
            if homing and dh < ahead + 1.5:
                return  # what is ahead lies beyond the target
            q = self.p + d * ahead + np.array([0.0, 0.0, FLY_R])
            dep, kind, vec = arena.penetration(q, FLY_R + 0.5)
            if vec is None:
                continue
            if kind == "rock" or (kind == "cap" and vec[2] > 0.0):
                self.alt_min, self.alt_min_until = self.p[2] + 5.0, t + 350.0
            elif not sac_on:
                side = d[0] * vec[1] - d[1] * vec[0]
                amp = math.copysign(math.radians(self._u((45.0, 80.0))), side if side else 1.0)
                self._saccade(t, amp, self._u(SACC_MS))
            return

    def _land_step(self, t: float, dt: float, arena: Arena, is_day: bool) -> None:
        """Touch down on the goal: drift over it and settle."""
        goal = self.route[-1] if self.route else self.goal
        to = goal - self.p
        dh = math.hypot(to[0], to[1])
        prev = self.p.copy()
        if dh > 1e-6:
            step = min(dh, min(0.06, dh / 25.0 + 0.005) * dt)
            self.p[0] += to[0] / dh * step
            self.p[1] += to[1] / dh * step
        self.p[2] = max(goal[2], self.p[2] - 0.08 * dt)
        self._collide(arena, prev)
        self.roll *= max(0.0, 1.0 - dt / 30.0)
        self.v = (self.p - prev) / max(dt, 1e-9)
        self.pitch = 0.0
        down = self.p[2] <= goal[2] + 0.1 and dh < 0.3
        if down:
            self.p = goal.copy()
            self._land(t, arena, is_day)
        elif t >= self.f_until:  # could not settle (held off by a prop): approach again
            self._count("land_timeouts")
            if self.p[2] - arena.surface_z(self.p) < 0.3:
                self._land(t, arena, is_day)
            else:
                self.fstate, self.f_until = "leg", t
                self.alt_min, self.alt_min_until = self.p[2] + 3.0, t + 300.0

    def _collide(self, arena: Arena, prev) -> np.ndarray | None:
        """Push the flying body out of any prop (staying on the side of a blade it came from).
        Returns the push, or None if it was clear."""
        up = np.array([0.0, 0.0, FLY_R])
        c, moved = arena.push_out(self.p + up, FLY_R + 0.02, prev=np.asarray(prev) + up)
        if moved <= 0.0:
            return None
        push = c - (self.p + up)
        self.p = c - up
        return push

    def _collide_walk(self, arena: Arena) -> None:
        """Walkers stay on the ground: push the body out of props sideways only."""
        c = np.array([self.p[0], self.p[1], FLY_R])
        for _ in range(4):
            _, _, v = arena.penetration(c, FLY_R + 0.05)
            if v is None:
                break
            if math.hypot(v[0], v[1]) < 1e-9:
                c[:2] = arena.free_ground(c, margin=FLY_R + 0.5)[:2]
                continue
            c[0] += v[0]
            c[1] += v[1]
        self.p[0], self.p[1] = c[0], c[1]

    def _land(self, t: float, arena: Arena, is_day: bool) -> None:
        self.p[2] = arena.surface_z(self.p)
        self.v[:] = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.wings = 0.0
        self.route = []
        self.fstate = ""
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
                c = math.cos(self.escape_elev)
                self.v = TAKEOFF_SPEED * np.array(
                    [
                        c * math.cos(self.escape_dir),
                        c * math.sin(self.escape_dir),
                        math.sin(self.escape_elev),
                    ]
                )
                self.set("ballistic", t)
            return
        if m == "ballistic":
            wings_on = self.t_wings is not None and t >= self.t_wings
            if not wings_on:
                self.v[2] -= G * dt
            prev = self.p
            self.p = self.p + self.v * dt
            push = self._collide(arena, prev)
            if push is not None:  # hit a prop: slide along it, bounce off a cap / leaf overhead
                n = push / max(float(np.linalg.norm(push)), 1e-12)
                vn = float(self.v @ n)
                if vn < 0:
                    self.v = self.v - 1.3 * vn * n
            self.pitch = -math.atan2(self.v[2], math.hypot(self.v[0], self.v[1]))
            if wings_on:
                self.wings = 1.0
                if t - self.t_wings > 60.0:  # straight wing-assisted climb first (M4), then panic
                    self._start_panic(t)
                    return
            if self.v[2] < 0 and self.p[2] <= arena.surface_z(self.p) + 0.06:
                self._land(t, arena, is_day)
            return
        if m == "flight":
            self.wings = 1.0
            self._flight_step(t, dt, arena, is_day, spider, bird)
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
                    self.fly_to(arena.free_ground([g[0], g[1], 0.0]), t, arena, evading=True)
            return
        if m == "rest" and not is_day and not arena.sheltered(self.p):  # exposed at night
            spot = _nearest(arena.shelter_spots(), self.p)
            if perched:
                self.fly_to(spot, t, arena)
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
                self.fly_to(spot, t, arena)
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
                        self.fly_to(goal, t, arena)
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
            self._collide_walk(arena)  # never into a rock, a stem or a fern stalk
            r = math.hypot(self.p[0], self.p[1])
            if r > arena.radius:
                self.p[:2] *= arena.radius / r
            self.leg_phase += step / 1.2  # one stride ~1.2 mm
            if t - self.stuck_t > STUCK_WALK_MS:  # < 1 mm net progress in 0.8 s: take off clear
                if np.linalg.norm(self.stuck_p[:2] - self.goal[:2]) - dist < STUCK_MM:
                    goal = self.goal if is_day else _nearest(arena.shelter_spots(), self.p)
                    self._count("unstick_walk")
                    self.fly_to(arena.free_ground(goal) if is_day else goal, t, arena)
                    return
                self._reset_stuck(t)

    def _reset_stuck(self, t: float) -> None:
        self.stuck_t, self.stuck_p = t, self.p.copy()

    def _steer(self, goal_dir, arena: Arena) -> float:
        """Heading towards the goal that slides around rocks and stems instead of pushing
        straight into them (radial repulsion + a tangential term on the goal's side)."""
        d = np.array(goal_dir, float)
        for cx, cy, rx, ry in (
            [(r.x, r.y, r.rx, r.ry) for r in arena.rocks]
            + [(m.x, m.y, m.stem_r, m.stem_r) for m in arena.mushrooms]
            + [(f.x, f.y, FERN_STALK_R, FERN_STALK_R) for f in arena.ferns]
        ):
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


def _cover_over(arena: Arena, p):
    """The cap or fern blade right above p (what a flight must leave or enter at its rim)."""
    for m in arena.mushrooms:
        if math.hypot(p[0] - m.x, p[1] - m.y) < m.cap_r + 1.0 and p[2] < m.cap_z:
            return m
    for f in arena.ferns:
        zl = leaf_z(f, p[0], p[1])
        if zl is not None and p[2] < zl:
            return f
    return None


def _cover_portal(arena: Arena, cov, toward, z: float = 2.0) -> np.ndarray:
    """A point just outside a cover's rim, low, on the side facing `toward` (or the nearest
    side clear of other props): a cap from any side; a fern blade only from its long sides
    (its tips droop to the ground)."""
    if isinstance(cov, Fern):
        c, s = math.cos(cov.yaw), math.sin(cov.yaw)
        dx, dy = toward[0] - cov.x, toward[1] - cov.y
        u0 = max(-0.4, min(0.4, (c * dx + s * dy) / cov.length))
        side0 = 1.0 if -s * dx + c * dy >= 0.0 else -1.0
        tries = [(u0, side0), (0.0, side0), (u0, -side0), (0.0, -side0)]
        for u, side in tries:
            off = cov.width * math.sqrt(1.0 - u * u) + 3.0
            x = cov.x + c * u * cov.length - s * side * off
            y = cov.y + s * u * cov.length + c * side * off
            q = np.array([x, y, 1.2])
            if arena.penetration(q + [0.0, 0.0, FLY_R], FLY_R + 1.0)[0] == 0.0:
                return q
        return q
    a0 = math.atan2(toward[1] - cov.y, toward[0] - cov.x)
    r = cov.cap_r + 3.0
    for k in range(16):
        a = a0 + (k + 1) // 2 * 0.4 * (1 if k % 2 else -1)
        q = np.array([cov.x + r * math.cos(a), cov.y + r * math.sin(a), z])
        if arena.penetration(q + [0.0, 0.0, FLY_R], FLY_R + 1.0)[0] == 0.0:
            return q
    return q


def _exit_portal(arena: Arena, cov, p, goal) -> np.ndarray:
    """Out from under a cover at its rim: under a tall cap at the height it is at."""
    z = 2.0 if isinstance(cov, Fern) else min(max(p[2], 1.5), cov.cap_z - 2.0)
    return _cover_portal(arena, cov, goal, z)


def _route_to(p, goal, arena: Arena) -> list:
    """Waypoints to goal: out from under the current cover at its rim, into the goal's cover
    at its rim, then the goal."""
    route = []
    here, there = _cover_over(arena, p), _cover_over(arena, goal)
    if here is not None and here is not there:
        route.append(_exit_portal(arena, here, p, goal))
    if there is not None and there is not here:
        route.append(_cover_portal(arena, there, route[-1] if route else p))
    route.append(np.asarray(goal, float).copy())
    return route


def _arc_hits(p, az: float, el: float, arena: Arena) -> int:
    """Prop contacts along the first 40 ms of a takeoff arc (wings off)."""
    c = math.cos(el)
    v = TAKEOFF_SPEED * np.array([c * math.cos(az), c * math.sin(az), math.sin(el)])
    hits = 0
    for k in range(1, 11):
        tt = 4.0 * k
        q = p + v * tt + np.array([0.0, 0.0, FLY_R - 0.5 * G * tt * tt])
        if arena.penetration(q, FLY_R + 0.3)[0] > 0.0:
            hits += 1
    return hits


def _voluntary_goal(fly: Fly, arena: Arena) -> np.ndarray:
    """A new place to fly to: a rock, a cap or open ground, not right here."""
    for _ in range(8):
        if fly.rng.random() < 0.5:
            spots = arena.landing_spots()
            goal = spots[int(fly.rng.integers(len(spots)))][1].copy()
        else:
            a = fly.rng.uniform(0, 2 * math.pi)
            rad = fly.rng.uniform(0.2, 0.8) * arena.radius
            goal = arena.free_ground([rad * math.cos(a), rad * math.sin(a), 0.0])
        if np.linalg.norm(goal[:2] - fly.p[:2]) > 15.0:
            return goal
    return goal


def _escape_destination(fly: Fly, arena: Arena, spider, bird) -> tuple[np.ndarray, str]:
    """Where to dart after the panic burst: cover, a perch, a cap or open ground, away from the
    predators, picked with noise so it is not the same place every time."""
    cands = [("cover", s) for s in arena.shelter_spots()] + list(arena.landing_spots())
    for _ in range(4):
        a = fly.rng.uniform(0, 2 * math.pi)
        rad = fly.rng.uniform(0.15, 0.85) * arena.radius
        cands.append(("open", arena.free_ground([rad * math.cos(a), rad * math.sin(a), 0.0])))
    threats = [] if spider is None else [spider.p[:2]]
    bird_near = bird is not None and bird.present
    if bird_near:
        threats.append(bird.p[:2])
    best, best_cost = None, math.inf
    for kind, q in cands:
        dq = float(np.linalg.norm(q[:2] - fly.p[:2]))
        dthr = min((float(np.linalg.norm(q[:2] - th)) for th in threats), default=200.0)
        if dq < 15.0 or dthr < 30.0:
            continue
        cost = 0.6 * dq - 0.8 * min(dthr, 120.0) + float(fly.rng.normal(0.0, 20.0))
        if kind == "cover" and bird_near:
            cost -= 25.0  # from a bird, under a cap or a leaf
        if cost < best_cost:
            best, best_cost = (q.copy(), kind), cost
    if best is None:
        a = math.atan2(fly.p[1], fly.p[0]) + math.pi
        return arena.free_ground([60.0 * math.cos(a), 60.0 * math.sin(a), 0.0]), "open"
    return best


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
BIRD_BODY_R = 5.0  # the bird's solid body (stooping, wings folded back), for prop clearance (mm)
BIRD_CLEAR = 0.5  # extra margin kept from props along a dive / climb-out corridor (mm)
DIVE_INTENT_MS = 1500.0  # a dive decided while props block the way waits this long for a clear line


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
    carry_mm: float = 25.0  # how far the dive carries on past the aim (clear of props)
    dive_wp: np.ndarray | None = None  # over the props first, then the stoop (None: straight in)
    dive_u: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))
    climb_dir: np.ndarray | None = None  # climb-out direction (unit), chosen clear of props
    climb_from: np.ndarray | None = None  # where the climb-out started (follow climb_dir 40 mm)
    guard: int = 0  # times the body had to be pushed out of a prop (should stay 0)
    dive_intent_until: float = 0.0  # decided to dive but the way was blocked: retry until then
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

    def swoop_now(self, t: float, fly: Fly, arena: Arena | None = None) -> None:
        """Appear high in front of the fly (inside its field of view) and dive at once, from a
        spot whose dive corridor clears the props (the first that does; else from overhead)."""
        az = fly.yaw + float(self.rng.uniform(-0.6, 0.6))
        tries = [(0.0, 70.0, 110.0)] + [
            (da, dist, h)
            for dist, h in ((70.0, 110.0), (55.0, 125.0), (35.0, 140.0))
            for da in (0.35, -0.35, 0.7, -0.7)
        ]
        self.leave_at = t + 15000.0
        for da, dist, h in tries:
            a = az + da
            self.p = np.array(
                [fly.p[0] + dist * math.cos(a), fly.p[1] + dist * math.sin(a), fly.p[2] + h]
            )
            if self._start_dive(t, fly, arena):
                return
        self.p = fly.p + np.array([0.0, 0.0, 150.0])  # straight down (pulls up if blocked)
        self._start_dive(t, fly, None)

    def _start_dive(self, t: float, fly: Fly, arena: Arena | None = None) -> bool:
        """Dive at the fly if the body's corridor to it clears every prop with margin: straight
        in, or (a cap or a rock in the way) over the props first and then a steep stoop. It
        carries on past the aim only as far as that stays clear."""
        aim = fly.p + np.array([0.0, 0.0, 0.6 + TALON_DROP])  # talons onto the fly
        wp = None
        if arena is not None:
            rad = BIRD_BODY_R + BIRD_CLEAR
            if not _corridor_clear(arena, self.p, aim, rad):
                wp = self._stoop_point(aim, arena, rad)
                if wp is None:
                    return False
        leg1 = float(np.linalg.norm(wp - self.p)) if wp is not None else 0.0
        start = wp if wp is not None else self.p
        d = aim - start
        dist = float(np.linalg.norm(d))
        u = d / max(dist, 1e-9)
        carry = 25.0
        if arena is not None:
            carry = 0.5  # always a little past the aim (the grab happens in the dive)
            while carry < 25.0:
                q = aim + (carry + 2.5) * u
                q[2] = max(q[2], 3.0)
                if arena.penetration(q, BIRD_BODY_R + BIRD_CLEAR)[0] > 0.0:
                    break
                carry += 2.5
        self.aim, self.carry_mm, self.climb_dir, self.dive_wp = aim, carry, None, wp
        self.dive_u = u
        first = (wp - self.p) / max(leg1, 1e-9) if wp is not None else u
        self.v = first * self.dive_speed
        self.dive_left = leg1 + dist + carry  # aims where the fly was, and carries on past it
        self.set("dive", t)
        return True

    def _stoop_point(self, aim, arena: Arena, rad: float):
        """A point above the props, over the fly, from which a steep stoop reaches the aim
        and to which the way from here is clear (None if there is none)."""
        h = max(arena.max_top() + rad + 2.0, aim[2] + 30.0)
        to = self.p[:2] - aim[:2]
        n = to / max(float(np.linalg.norm(to)), 1e-9)
        side = np.array([-n[1], n[0]])
        for off in (n * 8.0, np.zeros(2), n * 16.0, side * 8.0, -side * 8.0):
            wp = np.array([aim[0] + off[0], aim[1] + off[1], h])
            if _corridor_clear(arena, wp, aim, rad) and _corridor_clear(arena, self.p, wp, rad):
                return wp
        return None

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
                if self._seen and fly.mode != "caught":
                    committed = t < self.dive_intent_until
                    if (committed or self.rng.random() < 0.04) and (
                        IN_VIEW_WAIT_MS <= 0 or _fly_sees(fly, self.p, BIRD_R, arena)
                    ):  # ~ one dive in 25 looks at an exposed fly
                        if self._start_dive(t, fly, arena):
                            self.dive_intent_until = 0.0
                        elif not committed:  # props in the way: keep circling for a clear line
                            self.dive_intent_until = t + DIVE_INTENT_MS
            return
        self.loom_r = BIRD_R
        if m == "dive":
            up = min(1.0, (t + dt - self.t_mode) / BIRD_WINGS_MS)
            self.loom_r = BIRD_R + (BIRD_LOOM_R - BIRD_R) * up
            to_aim = self.dive_left - self.carry_mm  # straight at the aim, then on past it
            v = grab_speed(
                self.dive_speed, to_aim, self.loom_r, TALON_R, BIRD_BRAKE_DEG, BIRD_GRAB_MS
            )
            step = min(v * dt, self.dive_left)
            if self.dive_wp is not None:  # over the props, to the top of the stoop
                rem = float(np.linalg.norm(self.dive_wp - self.p))
                if rem <= step:
                    nxt = self.dive_wp + self.dive_u * (step - rem)
                    self.dive_wp = None
                    self.v = self.dive_u * self.dive_speed
                else:
                    nxt = self.p + (self.dive_wp - self.p) / rem * step
            else:
                nxt = self.p + self.v / max(float(np.linalg.norm(self.v)), 1e-9) * step
            if t >= self._next_look:
                self._next_look = t + 10.0
                stoop = self.dive_wp is None and arena.blocked(nxt, self.aim)
                if stoop or arena.sheltered(fly.p):
                    self.set("climb", t)  # cover in the way: pull up
                    return
            nxt[2] = max(nxt[2], 3.0)  # never into the ground
            if arena.penetration(nxt, BIRD_BODY_R)[0] > 0.0:
                self.set("climb", t)  # a prop ahead: pull out early
                return
            d = (nxt - self.p) / max(step, 1e-9)
            self.p = nxt
            self.dive_left -= step
            self.yaw = math.atan2(d[1], d[0])
            self.pitch = -math.asin(max(-1.0, min(1.0, d[2])))
            if self.dive_left <= 0:
                self.set("climb", t)
            return
        if m in ("climb", "carry"):
            if self.climb_dir is None:
                self._pull_up(arena)
            cd = self.climb_dir
            hd = math.atan2(cd[1], cd[0]) if math.hypot(cd[0], cd[1]) > 0.1 else self.yaw
            up = np.array(
                [
                    self.p[0] + 40.0 * math.cos(hd),
                    self.p[1] + 40.0 * math.sin(hd),
                    BIRD_ALT + 60.0,
                ]
            )
            if cd[2] < 0.7 and np.linalg.norm(self.p - self.climb_from) < 40.0:
                up = self.p + 40.0 * cd  # a shallow exit: out along it first, then up
            self._glide_to(up, 0.15, dt)
            self.p[2] = max(self.p[2], 3.0)
            if arena.penetration(self.p, BIRD_BODY_R)[0] > 0.0:  # last-resort guard
                self.p = arena.push_out(self.p, BIRD_BODY_R + 0.02)[0]
                self.guard += 1
            if self.p[2] >= BIRD_ALT + 40.0:
                self.climb_dir = None
                if m == "carry" or t >= self.leave_at or not is_day:
                    self.set("away", t)
                    self.next_visit = t + float(self.rng.uniform(*BIRD_AWAY_MS))
                else:
                    self.ang = math.atan2(self.p[1] - self.centre[1], self.p[0] - self.centre[0])
                    self.set("circle", t)

    def _pull_up(self, arena: Arena) -> None:
        """Start the climb-out: the first heading (ahead, then turning further) whose 40 mm
        climb at 50 deg clears the props, then shallower (out from under a cap), else straight
        up; the speed turns onto it (a flare, not a stall into the ground)."""
        self.climb_dir = np.array([0.0, 0.0, 1.0])
        self.climb_from = self.p.copy()
        for el in (math.radians(50.0), math.radians(25.0), 0.0):
            for off in (0.0, 0.6, -0.6, 1.2, -1.2, 2.0, -2.0, math.pi):
                h = self.yaw + off
                d = np.array([math.cos(h) * math.cos(el), math.sin(h) * math.cos(el), math.sin(el)])
                if _corridor_clear(arena, self.p, self.p + 40.0 * d, BIRD_BODY_R + BIRD_CLEAR):
                    self.climb_dir = d
                    break
            else:
                continue
            break
        sp = min(max(float(np.linalg.norm(self.v)), 0.12), 0.5)
        self.v = self.climb_dir * sp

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


def _corridor_clear(arena: Arena, a, b, rad: float, step: float = 2.0) -> bool:
    """Does a sphere of radius rad swept from a to b clear every prop?"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    top = arena.max_top() + rad
    if a[2] > top and b[2] > top:
        return True
    n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
    for k in range(n + 1):
        q = a + (b - a) * (k / n)
        if q[2] <= top and arena.penetration(q, rad)[0] > 0.0:
            return False
    return True


def bird_touching(fly: Fly, bird: Bird) -> bool:
    """The bird catches with its talons (the body may brush a fly that is already away)."""
    if bird.mode != "dive":
        return False
    (fx, fy, fz), (bx, by, bz) = fly.p.tolist(), bird.p.tolist()
    return math.dist((fx, fy, fz + 0.5), (bx, by, bz - TALON_DROP)) < TALON_R


def touching(fly: Fly, spider: Spider) -> bool:
    return float(np.linalg.norm(fly.p + [0, 0, 0.5] - spider.centre)) < SPIDER_R + 1.2
