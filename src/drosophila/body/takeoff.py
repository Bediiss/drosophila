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
    # Tarsal adhesion (3D phase 1): per-leg gain (µN at control 1); 0 = no adhesion actuators
    # (steps 1-3). On while standing, released on all legs at the TTM muscle onset.
    adhesion_gain: float = 0.0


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

    def __init__(self, coupling: CouplingConfig | None = None, arena=None):
        """arena: optional body.arena.ArenaConfig (visual threats, cameras) added to the world
        before compiling; none of it collides with the fly."""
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
        if self.cfg.adhesion_gain > 0:
            fly.add_leg_adhesion(gain=float(self.cfg.adhesion_gain))
        self.camera = fly.add_tracking_camera()
        world = FlatGroundWorld()
        spawn_pos, spawn_quat = (0.0, 0.0, 0.7), (1.0, 0.0, 0.0, 0.0)
        if arena is not None:
            arena.add_surfaces(world)  # before the fly, so FlyGym pairs the fly with them
            spawn_pos, spawn_quat = arena.spawn_pos, arena.spawn_quat
        world.add_fly(fly, spawn_pos, Rotation3D("quat", spawn_quat))
        self.arena = arena
        if arena is not None:
            arena.decorate(world.mjcf_root)
        self.sim = Simulation(world)
        if arena is not None:
            arena.bind(self.sim.mj_model)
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
        # the fly's own mass (its root's subtree), not the world's: arena bodies don't count
        root = int(m.body_rootid[self.thorax_id])
        self.weight = float(m.body_subtreemass[root]) * abs(float(m.opt.gravity[2]))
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
        live = self.begin(t0, w)
        live.leg_on, live.dlm_on, live.dlm_off = leg_on, dlm_on, dlm_off
        live.steps(n)
        return live.finish(cmd, empty)

    def begin(self, t0_ms: float, window: WindowConfig | None = None) -> LiveTrial:
        """Start a steppable trial at run-clock time t0_ms (reset, settle, record the standing
        state). Motor onsets are set on the returned object as they become known."""
        return LiveTrial(self, t0_ms, window or WindowConfig())

    def on_substrate(self) -> bool:
        """Is the fly touching the ground (legs, FlyGym's contact sensors) or, in an arena with
        surfaces, any substrate (floor, perch, slope; any fly geom)?"""
        if self.arena is not None and self.arena.has_surfaces:
            return self.arena.touching(self.sim.mj_data, self.arena.substrate_geoms)
        return bool(np.any(self.sim.get_ground_contact_info(self.fly.name)[0] > 0))


class LiveTrial:
    """One trial of the body, advanced step by step (shared by `Body.run` and the closed loop,
    M4 step 3). leg_on (per side 'l'/'r'), dlm_on and dlm_off are run-clock times (ms) and may
    be set at any time before the step they affect."""

    def __init__(self, body: Body, t0_ms: float, w: WindowConfig):
        self.b, self.w, self.t0, self.k = body, w, t0_ms, 0
        self.leg_on: dict[str, float] = {}
        self.on_step = None  # optional callback(t_ms, mj_data) before each physics step
        self.obstacle_ms = None  # first contact with an arena obstacle (e.g. a ceiling)
        self.adhesion_released_ms = None
        self.dlm_on: float | None = None
        self.dlm_off: float = math.inf
        sim, data = body.sim, body.sim.mj_data
        sim.reset()
        self.adhesive = body.cfg.adhesion_gain > 0
        if self.adhesive:
            sim.set_leg_adhesion_states(body.fly.name, np.ones(6))
        if body.arena is not None:
            body.arena.park(data)  # threats out of view until placed
        sim.warmup()
        self.z_stand = float(data.xpos[body.thorax_id][2])
        self.head0 = data.geom_xpos[body.head_geom].copy()
        self.dz_head_stand = float(self.head0[2] - data.geom_xpos[body.abd_geom][2])
        self.dz_head_at = None
        self.rec = (
            sim.set_trajectory_recorder(playback_speed=0.05, output_fps=30) if w.record else None
        )
        self.every = max(1, int(round(w.sample_ms / body.dt_ms)))
        self.traj = {"t_ms": [], "x": [], "y": [], "z": [], "com_x": [], "com_y": [], "com_z": []}
        self.ctrl = body.neutral.copy()
        self.takeoff_k = None
        self.airborne_run = 0
        self.need_run = max(1, int(round(1.0 / body.dt_ms)))  # airborne for 1 ms to count
        self.prev_pos = data.xpos[body.thorax_id].copy()
        self.vel_at, self.q_at, self.ang_hist, self.relanded = None, None, [], False

    @property
    def t_ms(self) -> float:
        """Run-clock time of the next step."""
        return self.t0 + self.k * self.b.dt_ms

    def head_xyz(self) -> np.ndarray:
        return self.b.sim.mj_data.geom_xpos[self.b.head_geom].copy()

    def steps(self, n: int) -> None:
        b, c, w = self.b, self.b.cfg, self.w
        sim, data = b.sim, b.sim.mj_data
        for _ in range(n):
            k = self.k
            t = self.t0 + k * b.dt_ms
            for s, ton in self.leg_on.items():
                if t >= ton:
                    for i, target in zip(b.jump_idx[s], c.jump_targets, strict=True):
                        self.ctrl[i] = target
            sim.set_actuator_inputs(b.fly.name, b.Act.POSITION, self.ctrl)
            if self.adhesive and self.leg_on and t >= min(self.leg_on.values()):
                sim.set_leg_adhesion_states(b.fly.name, np.zeros(6))  # released at TTM onset
                self.adhesive = False
                self.adhesion_released_ms = t
            if self.on_step is not None:
                self.on_step(t, data)  # e.g. move mocap threats to their position at t
            fz = (
                c.dlm_force_bw * b.weight
                if (self.dlm_on is not None and self.dlm_on <= t < self.dlm_off)
                else 0.0
            )
            data.xfrc_applied[b.thorax_id, :] = 0.0
            data.xfrc_applied[b.thorax_id, 2] = fz
            sim.step()
            if self.rec is not None:
                sim.record_as_needed()
            pos = data.xpos[b.thorax_id].copy()
            if k % self.every == 0:
                self.traj["t_ms"].append(t)
                for a, v in zip("xyz", pos, strict=True):
                    self.traj[a].append(float(v))
                com = data.subtree_com[b.thorax_id]  # whole-fly centre of mass
                for a, v in zip(("com_x", "com_y", "com_z"), com, strict=True):
                    self.traj[a].append(float(v))
            on = b.on_substrate()
            off = (not on) and pos[2] > self.z_stand + w.liftoff_clear_mm
            if (
                self.obstacle_ms is None
                and b.arena is not None
                and b.arena.obstacle_geoms
                and b.arena.touching(data, b.arena.obstacle_geoms)
            ):
                self.obstacle_ms = t
            if self.takeoff_k is None:
                self.airborne_run = self.airborne_run + 1 if off else 0
                if self.airborne_run >= self.need_run:
                    self.takeoff_k = k - self.need_run + 1
                    self.vel_at = (pos - self.prev_pos) / (sim.timestep)
                    self.q_at = data.xquat[b.thorax_id].copy()  # orientation at takeoff
                    self.dz_head_at = float(
                        data.geom_xpos[b.head_geom][2] - data.geom_xpos[b.abd_geom][2]
                    )
            else:
                if len(self.ang_hist) < int(10 / b.dt_ms):
                    self.ang_hist.append(np.linalg.norm(data.cvel[b.thorax_id][:3]))
                if on and t - (self.t0 + self.takeoff_k * b.dt_ms) > 2.0:
                    self.relanded = True
            self.prev_pos = pos
            self.k += 1

    def finish(self, cmd: MotorCommands, res: TakeoffResult) -> TakeoffResult:
        b, c = self.b, self.b.cfg
        traj = self.traj
        leg_on, dlm_on, dlm_off, t0 = self.leg_on, self.dlm_on, self.dlm_off, self.t0
        jump_on = min(leg_on.values()) if leg_on else None
        res.jump_onset_ms, res.dlm_onset_ms = jump_on, dlm_on
        res.trajectory = traj
        res.max_height_mm = float(max(traj["z"]) - self.z_stand) if traj["z"] else None
        t_end = t0 + (self.k - 1) * b.dt_ms
        res.dlm_on_at_end = bool(
            dlm_on is not None and dlm_on <= t_end < dlm_off and c.dlm_force_bw > 0
        )
        res.grounded_at_end = b.on_substrate()
        res.head_xyz_standing = tuple(float(v) for v in self.head0)
        if self.dz_head_at is not None:
            res.head_rise_at_takeoff_mm = self.dz_head_at - self.dz_head_stand
        res.recorded = self.rec.trajectory if self.rec is not None else None
        if self.takeoff_k is not None:
            tk = t0 + self.takeoff_k * b.dt_ms
            res.took_off, res.takeoff_ms = True, tk
            res.ttm_to_liftoff_ms = tk - jump_on if jump_on is not None else None
            # velocity over the 0.5 ms after takeoff (thorax trajectory)
            tt = np.array(traj["t_ms"])
            xyz = np.stack([traj[a] for a in "xyz"], axis=1)
            i0 = int(np.searchsorted(tt, tk))
            i1 = min(i0 + 2, len(tt) - 1)
            v = (xyz[i1] - xyz[i0]) / ((tt[i1] - tt[i0]) / 1000.0) if i1 > i0 else self.vel_at
            res.takeoff_speed_mm_s = float(np.linalg.norm(v))
            res.launch_angle_deg = float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]))))
            res.body_pitch_deg, res.body_roll_deg = _pitch_roll_deg(self.q_at)
            res.mean_angular_speed_deg_ms = (
                float(np.degrees(np.mean(self.ang_hist)) / 1000.0) if self.ang_hist else None
            )
            res.relanded = self.relanded
            if dlm_on is not None and c.dlm_force_bw > 0:
                tt2 = np.array(traj["t_ms"])
                z2 = np.array(traj["com_z"])  # whole-fly centre of mass
                m2 = (tt2 > max(tk, dlm_on) + 1.0) & (tt2 < min(dlm_off, tt2[-1]))
                if self.relanded:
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
