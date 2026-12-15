"""3D phase 2 scenes: geometry (no FlyGym) and physics checks (FlyGym)."""

import math

import numpy as np
import pytest

from drosophila.body.scenes import CEILING_GAP, PERCH_H, SCENES, SLOPE_DEG, build_scene, top_camera


def _box(scene, name):
    return next(b for b in scene.arena.boxes if b.name == name)


def test_perch_and_ceiling_geometry():
    p = build_scene("perch", 5.0)
    perch = _box(p, "perch")
    assert perch.pos[2] + perch.half_size[2] == pytest.approx(PERCH_H)  # top at 12 mm
    assert p.arena.spawn_pos[2] == pytest.approx(PERCH_H + 0.7)
    # the head-on r = 5 mm sphere aimed at the eye stays above the floor
    assert p.eye[2] - 5.0 > 0
    c = build_scene("ceiling", 5.0)
    ceil = _box(c, "ceiling")
    assert ceil.role == "obstacle"
    assert ceil.pos[2] - ceil.half_size[2] == pytest.approx(PERCH_H + CEILING_GAP)
    assert c.eye[2] + 5.0 < ceil.pos[2] - ceil.half_size[2]  # the sphere passes under it


def test_slope_geometry():
    s = build_scene("slope", 5.0)
    assert math.degrees(math.acos(s.normal @ np.array([0, 0, 1.0]))) == pytest.approx(SLOPE_DEG)
    assert s.normal[0] > 0  # surface falls away towards +x: the fly faces downhill
    box = _box(s, "slope")
    # the spawn point sits 0.7 mm above the box's top face, along the normal
    top = np.array(box.pos) + box.half_size[2] * s.normal
    assert (np.array(s.arena.spawn_pos) - top) @ s.normal == pytest.approx(0.7)


def test_scenes_build_and_rolling_flag():
    for name in SCENES:
        sc = build_scene(name, 5.0)
        assert len(sc.arena.threats) == 1 and len(sc.arena.cameras) == 2
        assert set(sc.cameras) == {c.name for c in sc.arena.cameras}
        assert sc.rolling == (name == "rolling")
    with pytest.raises(ValueError):
        build_scene("cliff")


def test_top_camera_looks_down_with_forward_up():
    cam = top_camera((0.8, 0.0, 1.2))
    x, y = np.array(cam.xyaxes()[:3]), np.array(cam.xyaxes()[3:])
    assert y @ np.array([1.0, 0, 0]) == pytest.approx(1.0)  # +x (forward) is up in the image
    assert abs(x @ y) < 1e-12


# ---- need FlyGym ---------------------------------------------------------------------------
def _scene_body(name, gain=10.0):
    pytest.importorskip("flygym")
    from drosophila.body.takeoff import Body, CouplingConfig

    sc = build_scene(name, 5.0)
    cfg = CouplingConfig(jump_kp=3000.0, jump_force=300.0, adhesion_gain=gain)
    return Body(cfg, arena=sc.arena), sc


def _stand(body, steps):
    from drosophila.body.takeoff import WindowConfig

    live = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0))
    h0 = live.head_xyz()
    live.steps(steps)
    return float(np.linalg.norm(live.head_xyz() - h0))


def test_slope_adhesion_holds_and_without_it_the_fly_slides():
    body, _ = _scene_body("slope")
    assert _stand(body, 5000) < 0.1  # mm over 500 ms (2.2 s: 0.1 µm)
    loose, _ = _scene_body("slope", gain=0.0)
    assert _stand(loose, 5000) > 0.5  # slides (2.2 s: 6.5 mm)


def test_slope_adhesion_released_at_ttm_onset_and_launch_tilts():
    from drosophila.body.takeoff import WindowConfig, synthetic_commands

    body, _ = _scene_body("slope")
    live = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=0.5))
    live.leg_on = {s: 100.71 for s in "lr"}
    live.steps(1100)
    assert live.adhesion_released_ms == pytest.approx(100.8)  # first step at/after onset
    r = body.run(synthetic_commands("LR"), WindowConfig(post_ms=40, sample_ms=0.5))
    assert r.took_off and abs(r.ttm_to_liftoff_ms - 5.09) <= 0.2 + 1e-9
    assert r.launch_angle_deg > 75  # steeper than on flat ground (65 deg)


def test_ceiling_is_a_real_obstacle():
    from drosophila.body.takeoff import WindowConfig

    body, _ = _scene_body("ceiling")
    live = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=0.5))
    live.leg_on = {s: 100.71 for s in "lr"}
    live.dlm_on = 103.82
    live.steps(1400)
    assert live.obstacle_ms is not None and 100.71 < live.obstacle_ms < 140.0
    # the open perch: the same jump never touches anything overhead
    body2, _ = _scene_body("perch")
    live2 = body2.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0, sample_ms=0.5))
    live2.leg_on = {s: 100.71 for s in "lr"}
    live2.dlm_on = 103.82
    live2.steps(1400)
    assert live2.obstacle_ms is None and live2.takeoff_k is not None


def test_rolling_trial_drift_is_measured_from_the_eye():
    """Regression: the rolling re-aim (centre at height r) must not leak into the drift."""
    pytest.importorskip("flygym")
    from drosophila.connectome.cache import REPO_ROOT

    if not (REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet").exists():
        pytest.skip("needs the local escape subgraph (data/)")
    import pandas as pd

    from drosophila.body.closed_loop import output_cells
    from drosophila.body.suite import coupling_from_files
    from drosophila.body.takeoff import Body
    from drosophila.body.threat3d import run_trial_3d
    from drosophila.experiments.baseline import load_baseline

    b = load_baseline()
    cells = output_cells(b, pd.read_parquet(REPO_ROOT / b.config["subgraph_dir"] / "nodes.parquet"))
    sc = build_scene("rolling", 5.0)
    body = Body(
        coupling_from_files("configs/m4_body.yaml", {"adhesion_gain": 10.0}), arena=sc.arena
    )
    tr = run_trial_3d(
        b,
        body,
        cells,
        dict(r_mm=5.0, rv_ms=8.0, elevation_deg=0.0, onset_ms=100.0),
        1,
        tail_ms=30.0,
        rolling=True,
    )
    assert tr.standing_drift_mm < 0.001
    assert tr.path.aim[2] == pytest.approx(5.0)  # centre rolls at height r
