"""Looming-object geometry and escape scoring (M4).

The loom of M2/M3 is defined only by r/v (object half-size / approach speed). M4 fixes a physical
object: a disc of radius `r_mm` approaching head-on along the fly's long axis, centred at the
height of the fly's head, at speed v = r / (r/v). Its swept volume is a horizontal cylinder of
radius r around that axis. The same geometry is reused by the closed-loop world (M4 step 3).

Escape success: the fly took off before the object reaches it (the object's front passes the
thorax's position along the approach axis), and its thorax then lies outside the swept cylinder
by at least `margin_mm` (the thorax half-width).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoomObject:
    r_mm: float  # disc radius
    rv_ms: float  # r/v of the loom

    @property
    def speed_mm_s(self) -> float:
        return self.r_mm / (self.rv_ms / 1000.0)

    def distance_mm(self, t_to_collision_ms: float) -> float:
        """Object distance from the eye at a time before collision."""
        return self.speed_mm_s * t_to_collision_ms / 1000.0

    def angle_deg(self, t_to_collision_ms: float) -> float:
        """Full angular size seen from the eye: 2 atan(r / d) (= 2 atan(r/v / t))."""
        if t_to_collision_ms <= 0:
            return 180.0
        return math.degrees(2 * math.atan(self.rv_ms / t_to_collision_ms))


def clearance_mm(thorax_xyz, axis_point, r_mm: float) -> float:
    """Distance of the thorax outside the swept cylinder (axis along x through axis_point);
    negative means inside."""
    p = np.asarray(thorax_xyz, dtype=float)
    a = np.asarray(axis_point, dtype=float)
    radial = math.hypot(p[1] - a[1], p[2] - a[2])
    return radial - r_mm


def score_escape(
    took_off: bool,
    takeoff_ms,
    collision_ms: float,
    traj: dict,
    axis_point,
    r_mm: float,
    margin_mm: float,
    rv_ms: float,
) -> dict:
    """Takeoff before contact and clear of the object's path when the object reaches the fly.

    The object's front moves along -x: at time t it is at x_obj(t) = x_head0 + v (t_coll - t),
    reaching the fly's initial head position at the projected collision. Contact time is when
    x_obj passes the thorax's x (the fly may jump towards or away from the object); clearance is
    the thorax's radial distance from the approach axis then, minus r.
    """
    out = {
        "collision_in_window": False,
        "clearance_at_collision_mm": None,
        "escaped": False,
        "contact_ms": None,
    }
    if not traj or not traj.get("t_ms") or math.isnan(collision_ms):
        return out
    t = np.asarray(traj["t_ms"], dtype=float)
    x = np.asarray(traj["x"], dtype=float)
    obj = LoomObject(r_mm, rv_ms)
    x_obj = axis_point[0] + obj.speed_mm_s * (collision_ms - t) / 1000.0
    passed = np.nonzero(x_obj <= x)[0]
    if len(passed) == 0:
        return out  # object hasn't reached the fly within the window
    i = int(passed[0])
    if i == 0 and x_obj[0] < x[0]:
        return out  # already passed before the window: not scoreable
    xyz = (traj["x"][i], traj["y"][i], traj["z"][i])
    c = clearance_mm(xyz, axis_point, r_mm)
    out.update(collision_in_window=True, clearance_at_collision_mm=float(c), contact_ms=float(t[i]))
    out["escaped"] = bool(
        took_off and takeoff_ms is not None and takeoff_ms < t[i] and c >= margin_mm
    )
    return out
