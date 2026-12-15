"""3D phase 1: a visible looming sphere, continuous closed loop from t = 0, exact clearance.

The threat is a sphere of radius r on a straight path aimed at the fly's standing eye, from the
front (elevation 0) or from the front and above (elevation > 0: a dive), at speed v = r / (r/v).
It is kinematic (a mocap body, no collisions, no mass): it moves on regardless of the fly or the
ground. Its centre reaches the standing eye at t_c; it appears (10 deg from the standing eye) at
the loom onset.

What the fly sees (the encoder's input) is the exact projection of that sphere from the live eye:
theta = 2 arcsin(r / D), D = eye-to-centre distance, theta = 180 deg once the eye is inside the
sphere; capped at 90 deg inside the causal encoder (ADR 0012). From the standing eye this is
2 arcsin(r/v / tau), tau = t_c - t: 90 deg at tau = sqrt(2) r/v, surface contact at tau = r/v.
(ADR 0011's disc gives 2 arctan(r/v / tau); the two agree within 1% below 25 deg.)

Contact and clearance are exact geometry: the signed distance between the sphere and every
geom of the fly (MuJoCo's mj_geomDistance), every 0.1 ms while the sphere is near the fly.
Escape = the sphere never touches the fly. The body runs continuously from t = 0 with tarsal
adhesion (released at the TTM onset), so no standing creep (3D phase 1, step 1A).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from drosophila.body.arena import ArenaConfig, SphereThreat, three_quarter_camera
from drosophila.body.closed_loop import _per_target, causal_encoder
from drosophila.body.motor import MotorCommands
from drosophila.body.takeoff import Body, TakeoffResult, WindowConfig
from drosophila.experiments.baseline import Baseline

START_DEG = 10.0
CAP_DEG = 90.0
THREAT = "threat"


@dataclass(frozen=True)
class SpherePath:
    r_mm: float
    rv_ms: float
    elevation_deg: float  # 0 = level frontal; > 0 = coming from the front and above
    aim: tuple[float, float, float]  # the standing eye (mm)
    onset_ms: float = 400.0

    @property
    def v(self) -> float:  # mm per ms
        return self.r_mm / self.rv_ms

    @property
    def u(self) -> np.ndarray:  # unit vector from the aim point towards the threat's origin
        e = math.radians(self.elevation_deg)
        return np.array([math.cos(e), 0.0, math.sin(e)])

    @property
    def d0_mm(self) -> float:  # centre distance at onset: theta = START_DEG from the aim point
        return self.r_mm / math.sin(math.radians(START_DEG) / 2)

    @property
    def t_c(self) -> float:  # centre reaches the aim point
        return self.onset_ms + self.d0_mm / self.v

    @property
    def stop_ms(self) -> float:  # theta from the aim point reaches 90 deg
        return self.t_c - math.sqrt(2.0) * self.rv_ms

    @property
    def contact_ms(self) -> float:  # surface reaches the aim point
        return self.t_c - self.rv_ms

    def centre(self, t_ms: float) -> np.ndarray | None:
        if t_ms < self.onset_ms:
            return None
        return np.asarray(self.aim) + self.u * self.v * (self.t_c - t_ms)


def theta_sphere_deg(eye, centre, r_mm: float) -> float:
    if centre is None:
        return 0.0
    d = float(np.linalg.norm(np.asarray(centre) - np.asarray(eye)))
    if d <= r_mm:
        return 180.0
    return math.degrees(2.0 * math.asin(r_mm / d))


def arena_for(r_mm: float, aim=(0.83, 0.0, 1.16)) -> ArenaConfig:
    """The phase-1 flat arena: one sphere threat and two 3/4 side cameras, "cam34" (level
    approaches) and "cam34_high" (dives). aim: the standing eye (mm), for framing only.
    Phase 2 adds obstacles, slopes and more cameras here."""
    return ArenaConfig(
        [SphereThreat(THREAT, r_mm)],
        [
            three_quarter_camera(
                aim,
                distance_mm=24.0,
                azimuth_deg=-75.0,
                elevation_deg=18.0,
                ahead_mm=5.0,
                name="cam34",
                fovy=45.0,
            ),
            three_quarter_camera(
                aim,
                distance_mm=26.0,
                azimuth_deg=-100.0,
                elevation_deg=30.0,
                ahead_mm=5.0,
                name="cam34_high",
                fovy=50.0,
            ),
        ],
    )


@dataclass
class Trial3D:
    path: SpherePath
    seed: int
    t_end_ms: float  # cap
    t_stop_ms: float  # where the run actually ended
    commands: MotorCommands
    body: TakeoffResult
    min_clearance_mm: float  # min over the run of the sphere-to-fly signed distance
    contact_ms: float | None  # first time the sphere touches the fly
    unresolved: bool  # sphere could still reach the fly after t_end (extrapolation)
    theta: np.ndarray = field(repr=False)  # live theta at each brain step (1 per 0.1 ms)
    standing_drift_mm: float = 0.0  # max eye displacement before the first motor command
    recorded: object = field(repr=False, default=None)
    obstacle_ms: float | None = None  # first contact with an arena obstacle (ceiling)
    adhesion_released_ms: float | None = None
    eye0: tuple = ()  # standing eye


def _fly_geoms(model, threat_body: int) -> np.ndarray:
    return np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] not in (0, threat_body)])


def run_trial_3d(
    b: Baseline,
    body: Body,
    cells: dict[int, tuple[str, str]],
    path_kw: dict,
    seed: int,
    *,
    silence_types: tuple[str, ...] = (),
    tail_ms: float = 300.0,
    chunk: int = 50,
    record: bool = False,
    playback: float = 0.05,
    stop_when_decided: bool = True,
    stop_tail_ms: tuple[float, float] = (20.0, 1.0),
    rolling: bool = False,
) -> Trial3D:
    """One continuous closed-loop trial from t = 0 (brain and body), sphere threat.

    path_kw: SpherePath fields except `aim` (the standing eye, known once the body settles).
    The brain advances `chunk` steps at a time (<= the encoder delay, 9 ms): rates for a chunk
    depend only on theta at least 9 ms old, and motor onsets act >= 0.71 ms after their spike,
    so this is identical to stepping brain and body alternately every 0.1 ms.
    stop_when_decided: end the trial 20 ms after contact (a hit), or once the fly is provably
    clear: sphere farther than r + 4 mm from the centre of mass and receding, while the fly is
    grounded or flying straight under the DLM force (relative motion linear, so the distance
    only grows). Otherwise it runs to the cap; the outcome is the same either way.
    stop_tail_ms: (after a hit, after a clear escape) how long to keep running once decided.
    rolling: aim the centre at (eye x, eye y, r) instead of the eye: a sphere rolling on a
    flat floor at z = 0 (3D phase 2).
    """
    import mujoco as mj

    net, dt = b.circuit.built.net, b.circuit.params.dt
    c = body.cfg
    if c.mode != "coupled":
        raise ValueError("the closed loop implements the coupled mapping (ADR 0010) only")
    arena = body.arena
    if arena is None or THREAT not in arena._mocap:
        raise ValueError("body needs an arena with a sphere threat")
    model, data = body.sim.mj_model, body.sim.mj_data
    threat_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, THREAT)
    threat_geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"{THREAT}_geom")
    if float(model.geom_size[threat_geom][0]) != path_kw["r_mm"]:
        raise ValueError("arena sphere radius differs from the path radius")
    fly_geoms = _fly_geoms(model, threat_body)

    enc = causal_encoder(b)
    if chunk > min(enc.k_v, enc.k_s):
        raise ValueError("chunk must not exceed the encoder delay")
    c4, c2 = b.circuit.idx("LC4"), b.circuit.idx("LPLC2")
    state = net.start(
        n_trials=1,
        seed=seed,
        poisson_targets=c4 + c2,
        background=b.background,
        v_th_mv=b.v_th_mv,
        silenced=b.circuit.idx(*silence_types) if silence_types else None,
    )

    live = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=0.5, record=record))
    if record:  # finer video timing than the takeoff runs
        live.rec = body.sim.set_trajectory_recorder(playback_speed=playback, output_fps=30)
    aim = tuple(float(x) for x in live.head_xyz())
    eye_standing = np.asarray(aim)  # drift reference (before any rolling re-aim)
    if rolling:
        aim = (aim[0], aim[1], float(path_kw["r_mm"]))
    path = SpherePath(aim=aim, **path_kw)
    brain_end = path.stop_ms + tail_ms
    t_end = max(brain_end, path.t_c + (path.r_mm + 15.0) / path.v)
    n_brain, n_total = round(brain_end / dt), round(t_end / dt)

    theta = np.zeros(n_brain)
    spikes, first = [], {"TTMn": None, "DLMn": None}
    near = path.r_mm + 4.0  # check geoms when the centre is this close to the centre of mass
    min_clear, contact = math.inf, None
    drift, eye0 = 0.0, eye_standing

    def place(t_ms, _data):
        cen = path.centre(t_ms)
        arena.place(data, THREAT, cen if cen is not None else (0.0, 0.0, -1000.0))

    live.on_step = place
    k = 0
    d_prev, stop_at = math.inf, None
    while k < n_total and (stop_at is None or k * dt < stop_at):
        n = min(chunk, n_total - k)
        r4 = r2 = []
        if k < n_brain:
            n = min(n, n_brain - k)
            r4 = [enc.g4 * enc.q_v[i] for i in range(n)]  # outputs already queued (delay)
            r2 = [enc.g2 * enc.q_s[i] for i in range(n)]
            res, _ = net.advance(
                state, n, _per_target(np.array(r4), np.array(r2), len(c4), len(c2))
            )
            if len(res.neuron):
                spikes.append(np.stack([res.neuron, res.step], axis=1))
                for i, s in zip(res.neuron.tolist(), res.step.tolist(), strict=True):
                    name = cells.get(i, (None,))[0]
                    if name in first and first[name] is None:
                        t = s * dt
                        first[name] = t
                        if name == "TTMn":
                            live.leg_on = {sd: t + c.ttm_delay_ms for sd in "lr"}
                        else:
                            live.dlm_on = t + c.dlm_delay_ms
                            live.dlm_off = (
                                live.dlm_on + c.dlm_duration_ms if c.dlm_duration_ms else math.inf
                            )
        done = n
        for j in range(n):
            kk = k + j
            if stop_at is not None and kk * dt >= stop_at:
                done = j  # decided: stop at this exact step
                break
            # state as MuJoCo reports it after the previous step: time t_s = (kk - 1) dt
            t_s = max(kk - 1, 0) * dt
            eye = live.head_xyz()
            cen = path.centre(t_s)
            if kk < n_brain:
                th = theta_sphere_deg(eye, cen, path.r_mm)
                theta[kk] = th
                out = enc.step(th)
                # the brain already used this step's rates, read from the encoder's delay queue
                assert out == (r4[j], r2[j]), (out, r4[j], r2[j])
            if first["TTMn"] is None and first["DLMn"] is None:
                drift = max(drift, float(np.linalg.norm(eye - eye0)))
            if cen is not None and contact is None:
                com = data.subtree_com[body.thorax_id]
                d_c = float(np.linalg.norm(cen - com))
                if (
                    stop_when_decided
                    and stop_at is None
                    and live.takeoff_k is not None
                    and d_c > near
                    and d_c > d_prev
                    and t_s > path.contact_ms
                    and (live.dlm_on is not None and t_s >= live.dlm_on or live.relanded)
                ):
                    stop_at = t_s + stop_tail_ms[1]  # clear and receding: decided
                d_prev = d_c
                if d_c < near:
                    data.geom_xpos[threat_geom] = cen  # the sphere at the same time as the fly
                    dmin = min(
                        mj.mj_geomDistance(model, data, int(threat_geom), int(g), 10.0, None)
                        for g in fly_geoms
                    )
                    if dmin < min_clear:
                        min_clear = dmin
                    if dmin <= 0.0:
                        contact = t_s
                        if stop_when_decided:
                            stop_at = t_s + stop_tail_ms[0]
            live.steps(1)
        k += done

    # could the sphere still reach the fly after t_end? (extrapolate both linearly)
    unresolved = False
    if contact is None:
        com = np.array(data.subtree_com[body.thorax_id])
        tr = live.traj
        if len(tr["t_ms"]) >= 6:
            vel = (
                np.array([tr["com_x"][-1], tr["com_y"][-1], tr["com_z"][-1]])
                - np.array([tr["com_x"][-6], tr["com_y"][-6], tr["com_z"][-6]])
            ) / (tr["t_ms"][-1] - tr["t_ms"][-6])
        else:
            vel = np.zeros(3)
        rel_p = path.centre(t_end) - com
        rel_v = -path.u * path.v - vel
        tt = max(0.0, -float(rel_p @ rel_v) / float(rel_v @ rel_v)) if rel_v @ rel_v > 0 else 0.0
        closest = float(np.linalg.norm(rel_p + rel_v * tt))
        unresolved = bool(tt > 0 and closest < path.r_mm + 2.0)

    sp = np.concatenate(spikes) if spikes else np.empty((0, 2), np.int64)
    sp = sp[sp[:, 1] < k]  # the brain may have run ahead of the stop within its chunk
    theta = theta[:k] if k < len(theta) else theta
    by: dict[str, dict[str, list[float]]] = {}
    for i, s in sp.tolist():
        if i in cells:
            name, side = cells[i]
            by.setdefault(name, {}).setdefault(side, []).append(s * dt)
    cmd = MotorCommands(
        "threat3d",
        "control" if not silence_types else "silence_" + "_".join(silence_types),
        float(path.rv_ms),
        int(seed),
        path.onset_ms,
        path.stop_ms,
        path.contact_ms,
        {n: {s: tuple(sorted(x)) for s, x in d.items()} for n, d in by.items()},
    )
    res_body = live.finish(
        cmd, TakeoffResult({"seed": seed}, c.mode, None, None, None, False, *([None] * 10))
    )
    res_body.motor_onset_ms = min((x for x in first.values() if x is not None), default=None)
    return Trial3D(
        path,
        seed,
        t_end,
        k * dt,
        cmd,
        res_body,
        float(min_clear),
        contact,
        unresolved,
        theta,
        drift,
        res_body.recorded,
        live.obstacle_ms,
        live.adhesion_released_ms,
        tuple(float(x) for x in eye0),
    )
