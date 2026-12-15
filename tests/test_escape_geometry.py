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
