"""Brain-driven takeoff in FlyGym (M4, ADR 0009/0010).

The body is FlyGym's NeuroMechFlyWithSeparateTrochanterFemur on flat ground, legs position-
actuated at the neutral (standing) pose, no leg adhesion. Motor commands map to the body as
follows (ADR 0010; every number is literature-derived or assumed, see `CouplingConfig`):

- TTMn -> jump: after a neuromuscular delay, the middle legs' coxa-trochanter and femur-tibia
  pitch targets switch from the standing pose to extension, driven by stiff, strong position
  actuators. "coupled" (main mode): the first TTMn spike on either side extends both middle
  legs. "literal" (sensitivity): each side's TTMn extends only its own middle leg.
- DLMn -> wing force: NeuroMechFly has no wing DoFs, so the first DLMn spike (either side,
  applied once) turns on an upward thorax force of `dlm_force_bw` body weights after a delay,
  standing in for flight force.

Physics only runs around the motor event (`pre_ms` before the first TTMn/DLMn spike to `post_ms`
after it); the fly stands still before that. Outputs: takeoff time, kinematics and a thorax
trajectory. Units: mm, s, g (FlyGym); forces in g·mm/s² (= µN), torques in µN·mm.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from drosophila.body.motor import MotorCommands

JUMP_DOFS = ("{s}m_coxa-{s}m_trochanter-pitch", "{s}m_femur-{s}m_tibia-pitch")


@dataclass(frozen=True)
class CouplingConfig:
    mode: str = "coupled"  # "coupled" (main) or "literal" (sensitivity), ADR 0010
    # TTM: GF -> TTM muscle 0.81 ms (von Reyn 2014, citing earlier work) minus the model's
    # GF -> TTMn spike latency (0.1 ms, electrical jump + one step) = 0.71 ms TTMn -> muscle.
    ttm_delay_ms: float = 0.71
    jump_targets: tuple[float, float] = (0.0, 0.0)  # extended coxa-trochanter, femur-tibia (rad)
    jump_kp: float = 2000.0  # position gain of the jump DoFs (calibrated)
    jump_force: float = 300.0  # torque limit of the jump DoFs, µN·mm (calibrated)
    # DLM: same neuromuscular delay as the TTM (assumed); force in body weights (assumed).
    dlm_delay_ms: float = 0.71
    dlm_force_bw: float = 1.0
    dlm_duration_ms: float | None = None  # None = until the end of the window
    stance_kp: float = 50.0
    actuate_tarsi: bool = True  # faster than passive tarsi in FlyGym 2.1.1 (step 1 timing)


@dataclass(frozen=True)
class WindowConfig:
    pre_ms: float = 5.0  # physics starts this long before the first motor spike
    post_ms: float = 100.0  # and runs this long after it
    sample_ms: float = 0.5  # trajectory sampling
    liftoff_clear_mm: float = 0.05  # thorax must rise this far above standing height
    record: bool = False  # FlyGym trajectory recorder (for rendering afterwards)
    # Simulate a trial with no motor spikes anyway (standing control), from this anchor time
    # (run clock, e.g. collision - 100 ms); None = skip physics and report no takeoff.
    standing_anchor_ms: float | None = None


@dataclass
class TakeoffResult:
    trial: dict
    mode: str
    motor_onset_ms: float | None  # first TTMn (or DLMn) spike, run clock
    jump_onset_ms: float | None  # TTM muscle onset
    dlm_onset_ms: float | None
    took_off: bool
    takeoff_ms: float | None  # run clock
    ttm_to_liftoff_ms: float | None
    takeoff_speed_mm_s: float | None
    launch_angle_deg: float | None  # elevation of the velocity at takeoff
    body_pitch_deg: float | None
    body_roll_deg: float | None
    max_height_mm: float | None
    mean_angular_speed_deg_ms: float | None  # 0-10 ms after takeoff (tumbling)
    relanded: bool | None
    takeoff_before_collision: bool | None
    trajectory: dict = field(default_factory=dict)  # t_ms, thorax x y z, com_x/y/z
    dlm_on_at_end: bool = False  # DLM force still applied when the window ends
    grounded_at_end: bool = True  # standing or relanded when the window ends
    head_xyz_standing: tuple | None = None  # approach axis point for escape scoring
    head_rise_at_takeoff_mm: float | None = None  # (head - abdomen tip) z, takeoff minus standing
    vz_sd_airborne_dlm_mm_s: float | None = None  # centre-of-mass vz SD; ~0 => DLM force world +z
    recorded: object = None


class Body:
    """One FlyGym simulation, reused across trials (reset per trial)."""

    def __init__(self, coupling: CouplingConfig | None = None):
        from flygym import Simulation
        from flygym.anatomy import AxisOrder, SeparateTrochanterFemurJointPreset, Skeleton
        from flygym.compose import (
            ActuatorType,
            FlatGroundWorld,
            KinematicPosePreset,
            NeuroMechFlyWithSeparateTrochanterFemur,
        )
        from flygym.utils.math import Rotation3D

        self.cfg = coupling or CouplingConfig()
        self.Act = ActuatorType
        fly = NeuroMechFlyWithSeparateTrochanterFemur()
        skel = Skeleton(
            axis_order=AxisOrder.YAW_PITCH_ROLL,
            joint_preset=SeparateTrochanterFemurJointPreset.LEGS_ONLY,
        )
        fly.add_joints(skel, neutral_pose=KinematicPosePreset.NEUTRAL)
        dofs = list(skel.iter_jointdofs())
        if not self.cfg.actuate_tarsi:
            dofs = [d for d in dofs if "tarsus" not in d.name.split("-")[1]]
        jump_names = {j.format(s=s) for j in JUMP_DOFS for s in "lr"}
        jump = [d for d in dofs if d.name in jump_names]
        rest = [d for d in dofs if d.name not in jump_names]
        fly.add_actuators(
            rest,
            ActuatorType.POSITION,
            neutral_input=KinematicPosePreset.NEUTRAL,
            kp=self.cfg.stance_kp,
        )
        fly.add_actuators(
            jump,
            ActuatorType.POSITION,
            neutral_input=KinematicPosePreset.NEUTRAL,
            kp=self.cfg.jump_kp,
            forcerange=(-self.cfg.jump_force, self.cfg.jump_force),
        )
        self.camera = fly.add_tracking_camera()
        world = FlatGroundWorld()
        world.add_fly(fly, (0.0, 0.0, 0.7), Rotation3D("quat", (1, 0, 0, 0)))
        self.sim = Simulation(world)
        self.fly = fly
        order = fly.get_actuated_jointdofs_order(ActuatorType.POSITION)
        self.names = [d.name for d in order]
        self.neutral = np.array(
            [fly.jointdof_to_neutralaction_by_type[ActuatorType.POSITION][d] for d in order]
        )
        self.jump_idx = {s: [self.names.index(j.format(s=s)) for j in JUMP_DOFS] for s in "lr"}
        import mujoco

        m = self.sim.mj_model
        self.thorax_id = next(i for i in range(m.nbody) if m.body(i).name.endswith("c_thorax"))
        # head and abdomen are fused into the thorax body (no joints): use their geoms
        self.head_geom = next(i for i in range(m.ngeom) if m.geom(i).name.endswith("c_head"))
        self.abd_geom = next(i for i in range(m.ngeom) if m.geom(i).name.endswith("c_abdomen6"))
        self.weight = float(m.body_subtreemass[0]) * abs(float(m.opt.gravity[2]))
        self._mujoco = mujoco
        self.dt_ms = self.sim.timestep * 1000.0

    def standing_height(self) -> float:
        self.sim.reset()
        self.sim.warmup()
        return float(self.sim.mj_data.xpos[self.thorax_id][2])

    def run(self, cmd: MotorCommands, window: WindowConfig | None = None) -> TakeoffResult:
        w = window or WindowConfig()
        c = self.cfg
        trial = {k: v for k, v in asdict(cmd).items() if k != "spikes"}
        first_ttm = cmd.first("TTMn")
        first_dlm = cmd.first("DLMn")
        onset = (
            min(x for x in (first_ttm, first_dlm) if x is not None)
            if (first_ttm is not None or first_dlm is not None)
            else None
        )
        empty = TakeoffResult(
            trial,
            c.mode,
            onset,
            None,
            None,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        if onset is None:
            if w.standing_anchor_ms is None:
                return empty  # no motor output: the fly keeps standing (scored analytically)
            onset = w.standing_anchor_ms + w.pre_ms  # standing control: physics, no commands
        # muscle onset per leg (run clock)
        leg_on: dict[str, float] = {}
        if first_ttm is not None:
            if c.mode == "coupled":
                leg_on = {s: first_ttm + c.ttm_delay_ms for s in "lr"}
            elif c.mode == "literal":
                for s, side in (("l", "L"), ("r", "R")):
                    t = cmd.first("TTMn", side)
                    if t is not None:
                        leg_on[s] = t + c.ttm_delay_ms
            else:
                raise ValueError(f"unknown coupling mode {c.mode!r}")
        dlm_on = first_dlm + c.dlm_delay_ms if first_dlm is not None else None  # once per trial
        dlm_off = (
            (dlm_on + c.dlm_duration_ms) if (dlm_on is not None and c.dlm_duration_ms) else math.inf
        )
        t0 = onset - w.pre_ms
        n = int(round((w.pre_ms + w.post_ms) / self.dt_ms))
        sim, data = self.sim, self.sim.mj_data
        sim.reset()
        sim.warmup()
        z_stand = float(data.xpos[self.thorax_id][2])
        head0 = data.geom_xpos[self.head_geom].copy()
        dz_head_stand = float(head0[2] - data.geom_xpos[self.abd_geom][2])
        dz_head_at = None
        rec = sim.set_trajectory_recorder(playback_speed=0.05, output_fps=30) if w.record else None
        every = max(1, int(round(w.sample_ms / self.dt_ms)))
        traj = {"t_ms": [], "x": [], "y": [], "z": [], "com_x": [], "com_y": [], "com_z": []}
        ctrl = self.neutral.copy()
        takeoff_k = None
        airborne_run = 0
        need_run = max(1, int(round(1.0 / self.dt_ms)))  # airborne for 1 ms to count
        prev_pos = data.xpos[self.thorax_id].copy()
        vel_at, q_at, ang_hist, relanded = None, None, [], False
        for k in range(n):
            t = t0 + k * self.dt_ms
            for s, ton in leg_on.items():
                if t >= ton:
                    for i, target in zip(self.jump_idx[s], c.jump_targets, strict=True):
                        ctrl[i] = target
            sim.set_actuator_inputs(self.fly.name, self.Act.POSITION, ctrl)
            fz = (
                c.dlm_force_bw * self.weight
                if (dlm_on is not None and dlm_on <= t < dlm_off)
                else 0.0
            )
            data.xfrc_applied[self.thorax_id, :] = 0.0
            data.xfrc_applied[self.thorax_id, 2] = fz
            sim.step()
            if rec is not None:
                sim.record_as_needed()
            pos = data.xpos[self.thorax_id].copy()
            if k % every == 0:
                traj["t_ms"].append(t)
                for a, v in zip("xyz", pos, strict=True):
                    traj[a].append(float(v))
                com = data.subtree_com[self.thorax_id]  # whole-fly centre of mass
                for a, v in zip(("com_x", "com_y", "com_z"), com, strict=True):
                    traj[a].append(float(v))
            contact = sim.get_ground_contact_info(self.fly.name)[0]
            off = bool(np.all(contact == 0)) and pos[2] > z_stand + w.liftoff_clear_mm
            if takeoff_k is None:
                airborne_run = airborne_run + 1 if off else 0
                if airborne_run >= need_run:
                    takeoff_k = k - need_run + 1
                    vel_at = (pos - prev_pos) / (self.sim.timestep)
                    q_at = data.xquat[self.thorax_id].copy()  # orientation at takeoff
                    dz_head_at = float(
                        data.geom_xpos[self.head_geom][2] - data.geom_xpos[self.abd_geom][2]
                    )
            else:
                if len(ang_hist) < int(10 / self.dt_ms):
                    ang_hist.append(np.linalg.norm(data.cvel[self.thorax_id][:3]))
                if np.any(contact > 0) and t - (t0 + takeoff_k * self.dt_ms) > 2.0:
                    relanded = True
            prev_pos = pos
        jump_on = min(leg_on.values()) if leg_on else None
        res = empty
        res.jump_onset_ms, res.dlm_onset_ms = jump_on, dlm_on
        res.trajectory = traj
        res.max_height_mm = float(max(traj["z"]) - z_stand) if traj["z"] else None
        t_end = t0 + (n - 1) * self.dt_ms
        res.dlm_on_at_end = bool(
            dlm_on is not None and dlm_on <= t_end < dlm_off and c.dlm_force_bw > 0
        )
        res.grounded_at_end = bool(np.any(sim.get_ground_contact_info(self.fly.name)[0] > 0))
        res.head_xyz_standing = tuple(float(v) for v in head0)
        if dz_head_at is not None:
            res.head_rise_at_takeoff_mm = dz_head_at - dz_head_stand
        res.recorded = rec.trajectory if rec is not None else None
        if takeoff_k is not None:
            tk = t0 + takeoff_k * self.dt_ms
            res.took_off, res.takeoff_ms = True, tk
            res.ttm_to_liftoff_ms = tk - jump_on if jump_on is not None else None
            # velocity over the 0.5 ms after takeoff (thorax trajectory)
            tt = np.array(traj["t_ms"])
            xyz = np.stack([traj[a] for a in "xyz"], axis=1)
            i0 = int(np.searchsorted(tt, tk))
            i1 = min(i0 + 2, len(tt) - 1)
            v = (xyz[i1] - xyz[i0]) / ((tt[i1] - tt[i0]) / 1000.0) if i1 > i0 else vel_at
            sp = float(np.linalg.norm(v))
            res.takeoff_speed_mm_s = sp
            res.launch_angle_deg = float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]))))
            res.body_pitch_deg, res.body_roll_deg = _pitch_roll_deg(q_at)
            res.mean_angular_speed_deg_ms = (
                float(np.degrees(np.mean(ang_hist)) / 1000.0) if ang_hist else None
            )
            res.relanded = relanded
            if dlm_on is not None and c.dlm_force_bw > 0:
                tt2 = np.array(traj["t_ms"])
                z2 = np.array(traj["com_z"])  # whole-fly centre of mass
                m2 = (tt2 > max(tk, dlm_on) + 1.0) & (tt2 < min(dlm_off, tt2[-1]))
                if relanded:
                    m2 &= tt2 < tk + 5.0
                if m2.sum() > 4:
                    vz = np.diff(z2[m2]) / (np.diff(tt2[m2]) / 1000.0)
                    res.vz_sd_airborne_dlm_mm_s = float(np.std(vz))
            res.takeoff_before_collision = (
                bool(tk < cmd.collision_ms) if not math.isnan(cmd.collision_ms) else None
            )
        return res


def _pitch_roll_deg(q) -> tuple[float, float]:
    w, x, y, z = (float(a) for a in q)
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return pitch, roll


def synthetic_commands(
    ttmn_sides: str = "LR", t_ms: float = 100.0, dlmn: bool = True, side_gap_ms: float = 0.0
) -> MotorCommands:
    """A test trial: TTMn (and PSI-driven DLMn 2.4 ms later, as in the frozen model) at t_ms."""
    sp: dict[str, dict[str, tuple[float, ...]]] = {"TTMn": {}, "DLMn": {}}
    for i, s in enumerate(ttmn_sides):
        ts = t_ms + i * side_gap_ms
        sp["TTMn"][s] = (ts,)
        if dlmn:
            sp["DLMn"][s] = (ts + 2.3,)
    return MotorCommands(
        "synthetic", "test", float("nan"), 0, float("nan"), float("nan"), float("nan"), sp
    )
