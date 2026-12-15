"""Closed loop (M4 step 3): the frozen brain and the FlyGym body, stepped together.

Each 0.1 ms step, in this order:
1. theta from the fly's current eye (head) position and the moving disc (ADR 0011 geometry);
2. one step of the causal encoder (`sim.encoder.CausalLoomEncoder`), frozen 15/10 Hz gains;
3. one brain step (`LIFNetwork.advance`), frozen M2 model;
4. new TTMn / DLMn spikes set the body's motor onsets (ADR 0010 coupling, delays > 0, so they
   always act on a later body step);
5. one body step.

The physical disc moves on to collision whatever the fly does; only the encoder's view is capped
at 90 deg (theta is clipped, so dtheta/dt stops when the cap is reached, as in the open-loop loom).

Live theta: the disc (radius r, centre on the approach axis, facing the fly) seen from the eye at
axial distance d in front of the disc and radial offset rho from the axis. We use its angular
extent along the meridian through the eye, atan2(r + rho, d) - atan2(rho - r, d): on the axis
this is the open-loop 2 atan(r / d) = 2 atan(r/v / t). Before the loom onset there is no object;
once the face reaches the eye's plane, theta is 180 deg if the eye is inside the disc's cylinder
(hit) and 0 if the disc went past.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from drosophila.body.escape import LoomObject
from drosophila.body.motor import MotorCommands
from drosophila.body.takeoff import Body, TakeoffResult, WindowConfig
from drosophila.experiments.baseline import Baseline
from drosophila.experiments.loom import GF_TYPE
from drosophila.sim.encoder import CausalLoomEncoder
from drosophila.sim.stimulus import Loom

START_DEG, STOP_DEG = 10.0, 90.0
OUTPUTS = {"GF": (GF_TYPE,), "TTMn": ("TTMn",), "PSI": ("PSI",), "DLMn": ("DLMn a, b", "DLMn c-f")}


def causal_encoder(b: Baseline) -> CausalLoomEncoder:
    """The causal encoder at the frozen gains and delays (no refit)."""
    e = b.encoder
    return CausalLoomEncoder(
        e.gain_lc4_hz,
        e.gain_lplc2_hz,
        b.circuit.params.dt,
        synaptic_delay_ms=e.synaptic_delay_ms,
        tau_m_ms=e.tau_m_ms,
        cap_deg=STOP_DEG,
    )


def theta_live_deg(eye_xyz, axis_point, x_front: float, r_mm: float) -> float:
    """Angular size (deg) of the disc whose face is at x = x_front (approaching along -x, axis
    through axis_point parallel to x), seen from eye_xyz."""
    d = x_front - float(eye_xyz[0])
    rho = math.hypot(float(eye_xyz[1]) - axis_point[1], float(eye_xyz[2]) - axis_point[2])
    if d <= 0:  # the disc's face has reached the eye's plane: hit (fills the view) or passed by
        return 180.0 if rho < r_mm else 0.0
    return math.degrees(math.atan2(r_mm + rho, d) - math.atan2(rho - r_mm, d))


def output_cells(b: Baseline, nodes) -> dict[int, tuple[str, str]]:
    """Network index -> (output type, side) for GF, TTMn, PSI and DLMn."""
    import re

    ids = b.circuit.built.ids
    info = nodes.set_index("bodyId").reindex(ids)
    out = {}
    for name, types in OUTPUTS.items():
        for i in b.circuit.idx(*types):
            inst = info.instance.iloc[i] if isinstance(info.instance.iloc[i], str) else ""
            m = re.search(r"_([LR])$", inst)
            out[i] = (name, m.group(1) if m else "")
    return out


def _brain_start(b: Baseline, seed: int, *, block_gf=False, record_gf=False, noise=True):
    c = b.circuit
    targets = c.idx("LC4") + c.idx("LPLC2")
    gf = c.idx(GF_TYPE)
    state = c.built.net.start(
        n_trials=1,
        seed=seed,
        poisson_targets=targets,
        no_spike=gf if block_gf else None,
        record_v=gf if record_gf else None,
        background=b.background if noise else None,
        v_th_mv=b.v_th_mv,
    )
    return state, len(c.idx("LC4")), len(c.idx("LPLC2"))


def _per_target(lc4_hz, lplc2_hz, n4, n2) -> np.ndarray:
    lc4_hz, lplc2_hz = np.atleast_1d(lc4_hz), np.atleast_1d(lplc2_hz)
    return np.concatenate(
        [np.repeat(lc4_hz[:, None], n4, 1), np.repeat(lplc2_hz[:, None], n2, 1)], axis=1
    )


def open_loop_rates(b: Baseline, rv_ms: float, onset_ms: float, tail_ms: float, causal: bool):
    """(t_ms, LC4 Hz, LPLC2 Hz, loom) for the open-loop loom: frozen NNLS or causal encoder."""
    lm = Loom(rv_ms=rv_ms, start_deg=START_DEG, stop_deg=STOP_DEG, onset_ms=onset_ms)
    dt = b.circuit.params.dt
    t = np.arange(round((onset_ms + lm.expansion_ms + tail_ms) / dt)) * dt
    enc = causal_encoder(b) if causal else None
    r = enc.rates_from_theta(lm.theta(t)) if enc else b.encoder.rates(lm, t, dt)
    return t, r["LC4"], r["LPLC2"], lm


def run_open_loop(
    b: Baseline,
    rv_ms: float,
    seed: int,
    *,
    causal: bool,
    onset_ms=400.0,
    tail_ms=300.0,
    block_gf=False,
    record_gf=False,
    noise=True,
):
    """One open-loop brain trial (n_trials = 1, same stepping as the closed loop).
    Returns (t_ms, spikes (neuron, step), gf_vm re rest or None, theta)."""
    t, r4, r2, lm = open_loop_rates(b, rv_ms, onset_ms, tail_ms, causal)
    state, n4, n2 = _brain_start(b, seed, block_gf=block_gf, record_gf=record_gf, noise=noise)
    res, rec = b.circuit.built.net.advance(state, len(t), _per_target(r4, r2, n4, n2))
    vm = None if rec is None else rec.numpy()[:, 0, :] - b.circuit.params.v_0
    return t, np.stack([res.neuron, res.step], axis=1), vm, lm.theta(t)


@dataclass
class ClosedLoopTrial:
    rv_ms: float
    seed: int
    onset_ms: float
    collision_ms: float  # projected (object reaches the standing eye)
    t_ms: np.ndarray
    theta_deg: np.ndarray  # theta at each brain step (live and uncapped once moving)
    spikes: np.ndarray  # (neuron, step), all neurons
    commands: MotorCommands
    body: TakeoffResult
    eye_xyz: np.ndarray = field(repr=False, default=None)  # (n_steps, 3), NaN = standing


def run_closed_loop(
    b: Baseline,
    body: Body,
    cells: dict[int, tuple[str, str]],
    rv_ms: float,
    seed: int,
    *,
    r_mm: float = 5.0,
    onset_ms: float = 400.0,
    tail_ms: float = 300.0,
    sample_ms: float = 1.0,
) -> ClosedLoopTrial:
    """One closed-loop trial, run to onset + expansion + tail (the open-loop duration).

    Until the brain's first motor spike (TTMn or DLMn) the fly stands in its settled pose: the
    eye is on the approach axis, so theta is exactly the open-loop loom's (ADR 0011). Physics
    starts at that spike, as in step 2 (whose body windows also start at the motor onset). The
    simulated standing fly is not static: without leg adhesion it creeps forward by ~0.4 mm/s,
    which would shift theta by up to ~20 ms at r/v 140 (docs/STATUS.md, M4 step 3). From the
    spike on, theta comes from the live eye position, so it diverges once the fly moves."""
    net, dt = b.circuit.built.net, b.circuit.params.dt
    if abs(body.dt_ms - dt) > 1e-12:
        raise ValueError("brain and body must share the timestep")
    c = body.cfg
    if c.mode != "coupled":
        raise ValueError("the closed loop implements the coupled mapping (ADR 0010) only")
    lm = Loom(rv_ms=rv_ms, start_deg=START_DEG, stop_deg=STOP_DEG, onset_ms=onset_ms)
    v = LoomObject(r_mm, rv_ms).speed_mm_s / 1000.0  # mm per ms
    n_total = round((onset_ms + lm.expansion_ms + tail_ms) / dt)
    k_on = round(onset_ms / dt)
    t_all = np.arange(n_total) * dt
    theta_open = lm.theta(t_all)
    enc = causal_encoder(b)
    state, n4, n2 = _brain_start(b, seed)
    theta = theta_open.copy()
    eyes = np.full((n_total, 3), np.nan)
    spikes = []

    # 1. before the onset: no object; the encoder output is 0, so one brain call
    out = np.array([enc.step(x) for x in theta_open[:k_on]])
    res, _ = net.advance(state, k_on, _per_target(out[:, 0], out[:, 1], n4, n2))
    spikes.append(np.stack([res.neuron, res.step], axis=1))

    # 2. step by step from the onset; the body joins at the first motor spike
    live, axis, t_coll = None, None, lm.collision_ms
    first = {"TTMn": None, "DLMn": None}
    for k in range(k_on, n_total):
        t = t_all[k]
        if live is not None:
            eye = live.head_xyz()
            eyes[k] = eye
            theta[k] = theta_live_deg(eye, axis, axis[0] + v * (t_coll - t), r_mm)
        r4, r2 = enc.step(theta[k])
        res, _ = net.advance(state, 1, _per_target(r4, r2, n4, n2))
        if len(res.neuron):
            spikes.append(np.stack([res.neuron, res.step], axis=1))
            for i in res.neuron.tolist():
                name = cells.get(i, (None,))[0]
                if name not in first or first[name] is not None:
                    continue
                first[name] = t
                if live is None:
                    live = body.begin(t, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=sample_ms))
                    axis = live.head_xyz()  # the standing eye: the approach axis (ADR 0011)
                    eyes[k] = axis
                if name == "TTMn":  # coupled (ADR 0010): both middle legs
                    live.leg_on = {s: t + c.ttm_delay_ms for s in "lr"}
                else:
                    live.dlm_on = t + c.dlm_delay_ms
                    live.dlm_off = (
                        live.dlm_on + c.dlm_duration_ms if c.dlm_duration_ms else math.inf
                    )
        if live is not None:
            live.steps(1)

    sp = np.concatenate(spikes) if spikes else np.empty((0, 2), np.int64)
    by: dict[str, dict[str, list[float]]] = {}
    for i, s in sp.tolist():
        if i in cells:
            name, side = cells[i]
            by.setdefault(name, {}).setdefault(side, []).append(s * dt)
    cmd = MotorCommands(
        "closed_loop",
        "control",
        float(rv_ms),
        int(seed),
        onset_ms,
        onset_ms + lm.expansion_ms,
        t_coll,
        {n: {s: tuple(sorted(x)) for s, x in d.items()} for n, d in by.items()},
    )
    trial = {"experiment": "closed_loop", "rv_ms": rv_ms, "trial": seed}
    res_body = TakeoffResult(trial, c.mode, None, None, None, False, *([None] * 10))
    if live is not None:  # else: no motor output, the fly keeps standing (as in step 2)
        res_body = live.finish(cmd, res_body)
    res_body.motor_onset_ms = min((x for x in first.values() if x is not None), default=None)
    return ClosedLoopTrial(rv_ms, seed, onset_ms, t_coll, t_all, theta, sp, cmd, res_body, eyes)
