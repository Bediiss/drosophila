"""Looming-object geometry and escape scoring (M4). Pure NumPy; runs in CI."""

import pytest

from drosophila.body.escape import LoomObject, clearance_mm, score_escape


def test_object_speed_and_angle():
    o = LoomObject(r_mm=5.0, rv_ms=40.0)
    assert o.speed_mm_s == pytest.approx(125.0)
    assert o.angle_deg(40.0) == pytest.approx(90.0)  # 2 atan(r/v / t) at t = r/v
    assert o.angle_deg(0.0) == 180.0


def test_clearance_is_radial_distance_minus_radius():
    assert clearance_mm((3.0, 0.0, 9.0), (0.0, 0.0, 1.0), 5.0) == pytest.approx(3.0)
    assert clearance_mm((0.0, 4.0, 1.0), (0.0, 0.0, 1.0), 5.0) == pytest.approx(-1.0)


def _traj(xs, zs, t0=0.0):
    return {"t_ms": [t0 + i for i in range(len(xs))], "x": xs, "y": [0.0] * len(xs), "z": zs}


def test_contact_happens_earlier_when_the_fly_moves_towards_the_object():
    # object (r 5 mm, r/v 10 ms -> 500 mm/s = 0.5 mm/ms) reaches the head at t = 10 ms;
    # the fly moves +x (towards it) at 0.5 mm/ms, so they meet at t = 5 ms
    xs = [0.5 * i for i in range(20)]
    zs = [1.0] * 20
    s = score_escape(True, 1.0, 10.0, _traj(xs, zs), (0.0, 0.0, 1.0), 5.0, 0.5, 10.0)
    assert s["contact_ms"] == pytest.approx(5.0)
    assert not s["escaped"]  # still on the axis


def test_escape_needs_takeoff_before_contact_and_clearance():
    zs = [1.0 + 0.8 * i for i in range(20)]  # rising 0.8 mm per ms
    xs = [0.0] * 20
    ok = score_escape(True, 1.0, 10.0, _traj(xs, zs), (0.0, 0.0, 1.0), 5.0, 0.5, 10.0)
    assert ok["contact_ms"] == pytest.approx(10.0) and ok["escaped"]  # 8 mm up at contact
    late = score_escape(True, 11.0, 10.0, _traj(xs, zs), (0.0, 0.0, 1.0), 5.0, 0.5, 10.0)
    assert not late["escaped"]


def test_fly_outrunning_a_slow_object_escapes():
    # object r 2.5 mm, r/v 40 ms -> 62.5 mm/s = 0.0625 mm/ms; fly flies away (-x) at
    # 0.17 mm/ms and up at 0.3 mm/ms with the DLM force on: the object never catches it
    xs = [-0.17 * i for i in range(50)]
    zs = [1.0 + 0.3 * i for i in range(50)]
    s = score_escape(
        True,
        1.0,
        20.0,
        _traj(xs, zs),
        (0.0, 0.0, 1.0),
        2.5,
        0.5,
        40.0,
        dlm_on_at_end=True,
        grounded_at_end=False,
    )
    assert s["outran"] and s["escaped"]


def test_landed_fly_is_caught_where_it_rests():
    # fly hopped back 3 mm and landed (grounded, on the axis height): the object reaches it later
    xs = [-3.0] * 30
    zs = [1.0] * 30
    s = score_escape(
        True,
        1.0,
        20.0,
        _traj(xs, zs),
        (0.0, 0.0, 1.0),
        2.5,
        0.5,
        40.0,
        grounded_at_end=True,
        ground_z_mm=1.0,
    )
    assert s["contact_extrapolated"] and not s["escaped"]
    assert s["contact_ms"] == pytest.approx(20.0 + 3.0 / 0.0625, abs=1.0)


def test_live_theta_on_axis_is_the_open_loop_loom():
    import math

    from drosophila.body.closed_loop import theta_live_deg
    from drosophila.sim.stimulus import Loom

    lm = Loom(rv_ms=40.0, onset_ms=0.0)
    r, v = 5.0, 5.0 / 40.0  # mm, mm/ms
    for t in (10.0, 200.0, 400.0):
        d = v * (lm.collision_ms - t)
        assert math.isclose(
            theta_live_deg((0, 0, 0), (0, 0, 0), d, r), float(lm.theta(t)), rel_tol=1e-12
        )


def test_live_theta_geometry():
    from drosophila.body.closed_loop import theta_live_deg

    on = theta_live_deg((0, 0, 0), (0, 0, 0), 10.0, 5.0)
    assert theta_live_deg((-2, 0, 0), (0, 0, 0), 10.0, 5.0) < on  # backing away: smaller
    assert theta_live_deg((0, 0, 3), (0, 0, 0), 10.0, 5.0) < on  # off axis: smaller
    assert theta_live_deg((0, 3, 0), (0, 0, 0), 10.0, 5.0) == theta_live_deg(
        (0, 0, -3), (0, 0, 0), 10.0, 5.0
    )  # symmetric about the axis
    assert theta_live_deg((11, 0, 0), (0, 0, 0), 10.0, 5.0) == 180.0  # disc reaches the eye: hit
    assert theta_live_deg((11, 0, 6), (0, 0, 0), 10.0, 5.0) == 0.0  # went past beside the eye
