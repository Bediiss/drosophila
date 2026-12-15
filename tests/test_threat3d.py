"""3D phase 1: sphere-path geometry, sphere projection, cameras; adhesion parity and chunked
stepping (these need FlyGym, and the last one the local data)."""

import math

import numpy as np
import pytest

from drosophila.body.arena import FixedCamera, three_quarter_camera
from drosophila.body.threat3d import SpherePath, theta_sphere_deg


def _path(el=0.0):
    return SpherePath(r_mm=5.0, rv_ms=40.0, elevation_deg=el, aim=(0.8, 0.0, 1.2), onset_ms=400.0)


@pytest.mark.parametrize("el", [0.0, 30.0, 60.0])
def test_sphere_path_landmarks(el):
    p = _path(el)
    aim = np.array(p.aim)
    assert p.centre(399.9) is None  # not there before the onset
    assert math.isclose(theta_sphere_deg(aim, p.centre(400.0), 5.0), 10.0, rel_tol=1e-9)
    assert math.isclose(theta_sphere_deg(aim, p.centre(p.stop_ms), 5.0), 90.0, rel_tol=1e-9)
    assert math.isclose(np.linalg.norm(p.centre(p.contact_ms) - aim), 5.0, rel_tol=1e-9)
    assert np.allclose(p.centre(p.t_c), aim)
    # the path comes from the front (+x) and, for dives, from above
    d = p.centre(500.0) - aim
    assert d[0] > 0 and math.isclose(math.degrees(math.atan2(d[2], d[0])), el, abs_tol=1e-9)


def test_sphere_projection_is_exact_and_matches_the_disc_when_small():
    assert theta_sphere_deg((0, 0, 0), (10.0, 0, 0), 5.0) == pytest.approx(60.0)  # 2 asin(1/2)
    assert theta_sphere_deg((0, 0, 0), (4.0, 0, 0), 5.0) == 180.0  # eye inside the sphere
    assert theta_sphere_deg((0, 0, 0), None, 5.0) == 0.0
    d = 60.0  # far away: sphere ~ disc, 2 atan(r/d)
    disc = math.degrees(2 * math.atan(5.0 / d))
    assert theta_sphere_deg((0, 0, 0), (d, 0, 0), 5.0) == pytest.approx(disc, rel=0.01)


def test_fixed_camera_looks_at_its_target():
    cam = three_quarter_camera((0.8, 0.0, 1.2), distance_mm=24.0, azimuth_deg=-75.0)
    x = np.array(cam.xyaxes()[:3])
    y = np.array(cam.xyaxes()[3:])
    f = np.array(cam.lookat) - np.array(cam.pos)
    assert np.isclose(np.linalg.norm(x), 1) and np.isclose(np.linalg.norm(y), 1)
    assert abs(x @ y) < 1e-12 and abs(x @ f) < 1e-9 and abs(y @ f) < 1e-9
    assert np.cross(x, y) @ f < 0  # MuJoCo cameras look along -z
    assert y[2] > 0  # upright
    assert isinstance(cam, FixedCamera)


# ---- need FlyGym ---------------------------------------------------------------------------
def _flygym():
    pytest.importorskip("flygym")


def test_adhesion_stops_standing_creep_and_keeps_the_jump():
    _flygym()
    from drosophila.body.takeoff import Body, CouplingConfig, WindowConfig, synthetic_commands

    body = Body(CouplingConfig(jump_kp=3000.0, jump_force=300.0, adhesion_gain=10.0))
    live = body.begin(0.0, WindowConfig(pre_ms=0.0, post_ms=0.0))
    h0 = live.head_xyz()
    live.steps(5000)  # 500 ms
    assert np.linalg.norm(live.head_xyz() - h0) < 0.05  # mm (no adhesion: ~0.23 mm)
    r = body.run(synthetic_commands("LR"), WindowConfig(post_ms=60))
    assert r.took_off and abs(r.ttm_to_liftoff_ms - 5.09) <= 0.2 + 1e-9
    assert r.takeoff_speed_mm_s == pytest.approx(418.0, rel=0.03)


def test_threat_sphere_does_not_change_the_physics():
    _flygym()
    from drosophila.body.takeoff import Body, CouplingConfig, WindowConfig, synthetic_commands
    from drosophila.body.threat3d import arena_for

    cfg = CouplingConfig(jump_kp=3000.0, jump_force=300.0, adhesion_gain=10.0)
    plain, decorated = Body(cfg), Body(cfg, arena=arena_for(5.0))
    assert decorated.weight == plain.weight
    a = plain.run(synthetic_commands("LR"), WindowConfig(post_ms=30))
    b = decorated.run(synthetic_commands("LR"), WindowConfig(post_ms=30))
    # weight is the fly's own mass (MuJoCo gives the mocap body ~1 µg): bit-identical physics
    assert a.trajectory["com_z"] == b.trajectory["com_z"]
    assert a.takeoff_speed_mm_s == b.takeoff_speed_mm_s


def test_chunked_brain_equals_per_step_closed_loop():
    """Advancing the brain 50 steps ahead of the body gives the same trial as alternating
    brain and body every step (rates depend only on theta >= 9 ms old)."""
    _flygym()
    from drosophila.connectome.cache import REPO_ROOT

    if not (REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet").exists():
        pytest.skip("needs the local escape subgraph (data/)")
    import pandas as pd

    from drosophila.body.closed_loop import output_cells
    from drosophila.body.suite import coupling_from_files
    from drosophila.body.takeoff import Body
    from drosophila.body.threat3d import arena_for, run_trial_3d
    from drosophila.experiments.baseline import load_baseline

    b = load_baseline()
    nodes = pd.read_parquet(REPO_ROOT / b.config["subgraph_dir"] / "nodes.parquet")
    cells = output_cells(b, nodes)
    body = Body(
        coupling_from_files("configs/m4_body.yaml", {"adhesion_gain": 10.0}), arena=arena_for(5.0)
    )
    kw = dict(r_mm=5.0, rv_ms=8.0, elevation_deg=0.0, onset_ms=100.0)
    seed = 2144796463  # takes off and is hit (smoke run), so the motor path is exercised
    one = run_trial_3d(b, body, cells, kw, seed, chunk=1, tail_ms=50.0)
    many = run_trial_3d(b, body, cells, kw, seed, chunk=50, tail_ms=50.0)
    assert np.array_equal(one.theta, many.theta)
    assert one.commands.spikes == many.commands.spikes
    assert one.body.takeoff_ms == many.body.takeoff_ms
    assert one.contact_ms == many.contact_ms
    assert one.t_stop_ms == many.t_stop_ms
    assert one.body.trajectory["com_z"] == many.body.trajectory["com_z"]
