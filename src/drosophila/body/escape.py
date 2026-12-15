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
    *,
    dlm_on_at_end: bool = False,
    grounded_at_end: bool = True,
    ground_z_mm: float | None = None,
    horizon_ms: float = 5000.0,
) -> dict:
    """Takeoff before contact and clear of the object's path when the object reaches the fly.

    The object's front moves along -x: x_obj(t) = x_head0 + v (t_coll - t), reaching the fly's
    initial head position at the projected collision. Contact is when x_obj passes the fly's
    centre of mass (the fly may jump towards or away from the object); clearance is the fly's
    radial distance from the approach axis then, minus r. If the window ends first, the fly's
    centre of mass is extrapolated: at rest if grounded; straight-line if the DLM force (1 body
    weight, net force 0) is on; ballistic (gravity) otherwise, until it reaches the ground.
    If the object never reaches it within `horizon_ms`, the fly has outrun it.
    """
    out = {
        "collision_in_window": False,
        "clearance_at_collision_mm": None,
        "escaped": False,
        "contact_ms": None,
        "contact_extrapolated": False,
        "outran": False,
    }
    if not traj or not traj.get("t_ms") or math.isnan(collision_ms):
        return out
    cx = "com_x" if traj.get("com_x") else "x"
    cy = "com_y" if traj.get("com_y") else "y"
    cz = "com_z" if traj.get("com_z") else "z"
    t = np.asarray(traj["t_ms"], dtype=float)
    x, y, z = (np.asarray(traj[k], dtype=float) for k in (cx, cy, cz))
    v = LoomObject(r_mm, rv_ms).speed_mm_s / 1000.0  # mm per ms
    x_obj = axis_point[0] + v * (collision_ms - t)
    if x_obj[0] < x[0]:
        return out  # object already past the fly when the window starts: not scoreable
    passed = np.nonzero(x_obj <= x)[0]
    if len(passed):
        i = int(passed[0])
        tc, pos = float(t[i]), (x[i], y[i], z[i])
    else:
        # extrapolate from the last 5 ms of the window
        k = max(0, len(t) - 6)
        dt = t[-1] - t[k]
        vel = np.array([(x[-1] - x[k]) / dt, (y[-1] - y[k]) / dt, (z[-1] - z[k]) / dt])
        if grounded_at_end:
            vel[:] = 0.0
        g = 0.0 if (dlm_on_at_end or grounded_at_end) else -9.81e-3  # mm/ms^2
        zg = ground_z_mm if ground_z_mm is not None else min(z)
        tt = np.arange(1.0, horizon_ms + 1.0)
        px = x[-1] + vel[0] * tt
        py = y[-1] + vel[1] * tt
        pz = z[-1] + vel[2] * tt + 0.5 * g * tt**2
        land = np.nonzero(pz < zg)[0]
        if len(land):  # rests on the ground from landing on
            j = int(land[0])
            px[j:], py[j:], pz[j:] = px[j], py[j], zg
        xo = axis_point[0] + v * (collision_ms - (t[-1] + tt))
        hit = np.nonzero(xo <= px)[0]
        if len(hit) == 0:
            out.update(outran=True, escaped=bool(took_off and takeoff_ms is not None))
            return out
        j = int(hit[0])
        tc, pos = float(t[-1] + tt[j]), (px[j], py[j], pz[j])
        out["contact_extrapolated"] = True
    c = clearance_mm(pos, axis_point, r_mm)
    out.update(collision_in_window=True, clearance_at_collision_mm=float(c), contact_ms=tc)
    out["escaped"] = bool(
        took_off and takeoff_ms is not None and takeoff_ms < tc and c >= margin_mm
    )
    return out
