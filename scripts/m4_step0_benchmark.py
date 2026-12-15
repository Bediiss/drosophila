"""M4 step 0: does FlyGym 2.1.1 build, step and render offscreen on this machine, and how fast?

Usage: uv run --group body python scripts/m4_step0_benchmark.py [seconds]   (default 1.0)

Builds NeuroMechFlyWithSeparateTrochanterFemur (leg joints, position actuators at the neutral
pose, no leg adhesion) on FlatGroundWorld, simulates `seconds` of standing, and reports:
- timestep and real-time factor (simulated / wall time) for physics alone;
- the same with FlyGym's headless trajectory recorder attached;
- offscreen rendering of the recorded trajectory afterwards (render_trajectories), timed, with
  one frame saved to data/runs/m4_step0/frame.png;
- the middle-leg joint DoF names (for the TTM jump, M4 step 1).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from drosophila.connectome.cache import REPO_ROOT


def build():
    from flygym import Simulation
    from flygym.anatomy import AxisOrder, SeparateTrochanterFemurJointPreset, Skeleton
    from flygym.compose import (
        ActuatorType,
        FlatGroundWorld,
        KinematicPosePreset,
        NeuroMechFlyWithSeparateTrochanterFemur,
    )
    from flygym.utils.math import Rotation3D

    fly = NeuroMechFlyWithSeparateTrochanterFemur()
    skel = Skeleton(
        axis_order=AxisOrder.YAW_PITCH_ROLL,
        joint_preset=SeparateTrochanterFemurJointPreset.LEGS_ONLY,
    )
    fly.add_joints(skel, neutral_pose=KinematicPosePreset.NEUTRAL)
    dofs = list(skel.iter_jointdofs())
    fly.add_actuators(
        dofs, ActuatorType.POSITION, neutral_input=KinematicPosePreset.NEUTRAL, kp=50.0
    )
    cam = fly.add_tracking_camera()
    world = FlatGroundWorld()
    world.add_fly(fly, (0.0, 0.0, 0.7), Rotation3D("quat", (1, 0, 0, 0)))
    sim = Simulation(world)
    return sim, fly, cam, dofs, ActuatorType


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    out = REPO_ROOT / "data/runs/m4_step0"
    out.mkdir(parents=True, exist_ok=True)
    import flygym
    import mujoco

    t0 = time.time()
    sim, fly, cam, dofs, act = build()
    build_s = time.time() - t0
    dt = sim.timestep
    n = int(round(seconds / dt))
    neutral = np.array(
        [
            fly.jointdof_to_neutralaction_by_type[act.POSITION][d]
            for d in fly.get_actuated_jointdofs_order(act.POSITION)
        ]
    )
    sim.reset()
    sim.warmup()
    t0 = time.time()
    for _ in range(n):
        sim.set_actuator_inputs(fly.name, act.POSITION, neutral)
        sim.step()
    phys_s = time.time() - t0
    z = sim.get_body_positions(fly.name)[0, 2]

    sim.reset()
    sim.warmup()
    rec = sim.set_trajectory_recorder(playback_speed=0.1, output_fps=30)
    t0 = time.time()
    for _ in range(n):
        sim.set_actuator_inputs(fly.name, act.POSITION, neutral)
        sim.step()
        sim.record_as_needed()
    rec_s = time.time() - t0

    from flygym import render_trajectories

    traj = rec.trajectory
    t0 = time.time()
    frames = render_trajectories(sim.mj_model, traj, cam.name, camera_res=(240, 320))
    render_s = time.time() - t0
    imgs = frames[0][cam.name]
    import imageio.v3 as iio

    iio.imwrite(out / "frame.png", imgs[len(imgs) // 2])
    lm = [d.name for d in fly.get_actuated_jointdofs_order(act.POSITION) if "lm_" in d.name]
    res = {
        "flygym": getattr(flygym, "__version__", "2.1.1"),
        "mujoco": mujoco.__version__,
        "timestep_ms": dt * 1000,
        "steps": n,
        "build_s": round(build_s, 2),
        "physics_rtf": round(seconds / phys_s, 3),
        "physics_with_recorder_rtf": round(seconds / rec_s, 3),
        "render_s": round(render_s, 2),
        "frames_rendered": int(len(imgs)),
        "render_ms_per_frame": round(1000 * render_s / max(len(imgs), 1), 1),
        "thorax_height_after_stand_mm": round(float(z), 3),
        "n_actuated_dofs": len(dofs),
        "middle_left_leg_dofs": lm,
    }
    (out / "benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
