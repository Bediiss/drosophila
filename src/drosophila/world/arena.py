"""The miniature clearing: mossy rocks (perches), mushrooms and fern leaves (cover), food.

Units mm, z up, ground at z = 0. Everything here is static geometry plus the two visibility
rules the brain's input depends on:

- line of sight: the segment between two eyes is blocked by rocks (ellipsoids), mushroom stems
  (vertical cylinders) and caps (horizontal slabs), and leaves (tilted ellipses);
- shelter: under a low mushroom cap or a fern leaf the fly is hidden: anything seen between a
  point inside a shelter and a point outside it is blocked (the gills / the drooping leaf).

Gate 2.5 adds solid colliders for bodies (fly, bird): cheap analytic volumes matching what the
client draws (rock half-ellipsoids, stem cylinders, cap domes with their underside, fern stalks
and the arched fern blade as a thin shell), each behind a bounding-box early exit. The visibility
rules above are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PEEK_MM = 6.0  # how close to a shelter's rim an eye must be to see underneath
CAP_DOME = 1.8  # cap dome height / cap thickness (as rendered)
CAP_UNDER = 0.2  # solid thickness below the cap's underside (gills), mm
FERN_STALK_R = 0.6  # fern stalk radius (as rendered), mm
LEAF_HALF = 0.35  # half-thickness of the fern blade shell, mm
LEAF_MIN_Z = 1.5  # below this the blade lies in the moss: no shell (a walker passes under/over)


@dataclass(frozen=True)
class Rock:
    x: float
    y: float
    rx: float  # horizontal radii
    ry: float
    h: float  # height of the top (z)

    @property
    def top(self) -> np.ndarray:
        return np.array([self.x, self.y, self.h])


@dataclass(frozen=True)
class Mushroom:
    x: float
    y: float
    stem_r: float
    cap_z: float  # underside of the cap
    cap_r: float
    cap_th: float
    glow: bool = False

    def shelter(self, p) -> bool:
        return math.hypot(p[0] - self.x, p[1] - self.y) < 0.8 * self.cap_r and p[2] < self.cap_z


@dataclass(frozen=True)
class Fern:
    x: float
    y: float
    yaw: float  # rad, leaf axis
    length: float  # along the axis (half-length)
    width: float  # half-width
    z: float  # height of the blade

    def shelter(self, p) -> bool:
        dx, dy = p[0] - self.x, p[1] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        u, v = c * dx + s * dy, -s * dx + c * dy
        return (u / self.length) ** 2 + (v / self.width) ** 2 < 0.7 and p[2] < self.z


@dataclass
class Arena:
    radius: float = 115.0
    rocks: list[Rock] = field(default_factory=list)
    mushrooms: list[Mushroom] = field(default_factory=list)
    ferns: list[Fern] = field(default_factory=list)
    food: list[tuple[float, float]] = field(default_factory=list)

    # ---- visibility ------------------------------------------------------------------------
    def sheltered(self, p) -> bool:
        return any(m.shelter(p) for m in self.mushrooms) or any(f.shelter(p) for f in self.ferns)

    def shelter_id(self, p):
        for i, m in enumerate(self.mushrooms):
            if m.shelter(p):
                return ("m", i)
        for i, f in enumerate(self.ferns):
            if f.shelter(p):
                return ("f", i)
        return None

    def _peeks(self, p, sid) -> bool:
        """A point right at a shelter's rim, low enough to look underneath, sees in (and is
        seen): cover protects against distant eyes, not against a predator at its edge."""
        kind, i = sid
        if kind == "m":
            m = self.mushrooms[i]
            d = math.hypot(p[0] - m.x, p[1] - m.y)
            return 0.8 * m.cap_r <= d <= m.cap_r + PEEK_MM and p[2] < m.cap_z
        f = self.ferns[i]
        c, s = math.cos(f.yaw), math.sin(f.yaw)
        u, v = c * (p[0] - f.x) + s * (p[1] - f.y), -s * (p[0] - f.x) + c * (p[1] - f.y)
        q = math.sqrt((u / f.length) ** 2 + (v / f.width) ** 2)
        return 0.83 <= q <= 1.0 + PEEK_MM / f.width and p[2] < f.z

    def rim_point(self, sid, toward) -> np.ndarray:
        """The point just outside a shelter's rim in the direction of `toward` (for peeking)."""
        kind, i = sid
        if kind == "m":
            m = self.mushrooms[i]
            a = math.atan2(toward[1] - m.y, toward[0] - m.x)
            r = m.cap_r + 0.5 * PEEK_MM
            return np.array([m.x + r * math.cos(a), m.y + r * math.sin(a), 0.0])
        f = self.ferns[i]
        a = math.atan2(toward[1] - f.y, toward[0] - f.x) - f.yaw
        u, v = math.cos(a), math.sin(a)
        k = 1.0 / math.sqrt((u / f.length) ** 2 + (v / f.width) ** 2) + 0.5 * PEEK_MM
        c, s = math.cos(f.yaw), math.sin(f.yaw)
        return np.array([f.x + k * (c * u - s * v), f.y + k * (s * u + c * v), 0.0])

    def in_rock(self, p, margin: float = 0.0) -> bool:
        """Is p inside (or under) a rock, footprint grown by margin? On top doesn't count."""
        for r in self.rocks:
            q = math.hypot((p[0] - r.x) / (r.rx + margin), (p[1] - r.y) / (r.ry + margin))
            if q < 1.0 and p[2] < self.rock_z(r, p) - 0.05:
                return True
        return False

    @staticmethod
    def rock_z(r: Rock, p) -> float:
        q2 = ((p[0] - r.x) / r.rx) ** 2 + ((p[1] - r.y) / r.ry) ** 2
        return r.h * math.sqrt(max(0.0, 1.0 - q2))

    def surface_z(self, p) -> float:
        """Height of the highest surface under p (ground, rock top, mushroom cap top) that is
        not above p: where something falling at p lands."""
        z = 0.0
        for r in self.rocks:
            rz = self.rock_z(r, p)
            if rz > z and rz <= p[2] + 0.5:
                z = rz
        for m in self.mushrooms:
            top = m.cap_z + CAP_DOME * m.cap_th
            if math.hypot(p[0] - m.x, p[1] - m.y) < 0.85 * m.cap_r and top <= p[2] + 0.5:
                z = max(z, top)
        return z

    def ceiling_z(self, p) -> float | None:
        """Underside of a cap or leaf right above p (a fly jumping there hits it), if any."""
        for m in self.mushrooms:
            if math.hypot(p[0] - m.x, p[1] - m.y) < m.cap_r and p[2] < m.cap_z:
                return m.cap_z
        for f in self.ferns:
            zl = leaf_z(f, p[0], p[1])
            if zl is not None and zl >= LEAF_MIN_Z and p[2] < zl:
                return zl
        return None

    def free_ground(self, p, margin: float = 2.0) -> np.ndarray:
        """The nearest ground point to p outside every rock footprint and stem (+ margin)."""
        q = np.array([float(p[0]), float(p[1]), 0.0])
        for _ in range(30):
            moved = False
            for r in self.rocks:
                dx, dy = q[0] - r.x, q[1] - r.y
                s = math.hypot(dx / (r.rx + margin), dy / (r.ry + margin))
                if s < 1.0:
                    if s < 1e-6:
                        dx, dy, s = 1.0, 0.0, 1e-6
                    q[0], q[1] = r.x + dx / s * 1.02, r.y + dy / s * 1.02
                    moved = True
            for m in self.mushrooms:
                dx, dy = q[0] - m.x, q[1] - m.y
                d = math.hypot(dx, dy)
                if d < m.stem_r + margin:
                    d = max(d, 1e-6)
                    q[0], q[1] = (
                        m.x + dx / d * (m.stem_r + margin) * 1.02,
                        m.y + dy / d * (m.stem_r + margin) * 1.02,
                    )
                    moved = True
            rr = math.hypot(q[0], q[1])
            if rr > self.radius - 2:
                q[:2] *= (self.radius - 2) / rr
                moved = True
            if not moved:
                break
        return q

    def landing_spots(self) -> list[tuple[str, np.ndarray]]:
        """Where a fly can fly to on its own: rock tops, mushroom cap tops, open ground."""
        out = [("rock", r.top + np.array([0.0, 0.0, 0.0])) for r in self.rocks]
        out += [
            ("cap", np.array([m.x, m.y, m.cap_z + CAP_DOME * m.cap_th])) for m in self.mushrooms
        ]
        return out

    def blocked(self, a, b) -> bool:
        """Is the line of sight between points a and b blocked?"""
        a = (float(a[0]), float(a[1]), float(a[2]))
        b = (float(b[0]), float(b[1]), float(b[2]))
        sa, sb = self.shelter_id(a), self.shelter_id(b)
        if sa != sb:  # one end is tucked under cover, the other isn't: hidden ...
            inside, outside, sid = (a, b, sa) if sa is not None else (b, a, sb)
            if not self._peeks(outside, sid):  # ... unless the other end peeks in at the rim
                return True
        x0, x1 = min(a[0], b[0]), max(a[0], b[0])
        y0, y1 = min(a[1], b[1]), max(a[1], b[1])
        z0, z1 = min(a[2], b[2]), max(a[2], b[2])
        for bx0, bx1, by0, by1, bz0, bz1, kind, o in self._boxes():
            if x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1 or z1 < bz0 or z0 > bz1:
                continue  # the segment can't reach this obstacle (exact: same answer, faster)
            if kind == 0:
                if _seg_ellipsoid(a, b, o):
                    return True
            elif kind == 1:
                if _seg_vcyl(a, b, o.x, o.y, o.stem_r, o.cap_z):
                    return True
                if _seg_slab(a, b, o.x, o.y, o.cap_r, o.cap_z, o.cap_z + o.cap_th):
                    return True
            elif _seg_leaf(a, b, o):
                return True
        return False

    def _boxes(self) -> list:
        """Axis-aligned bounds of every occluder (cached; rebuilt if the lists change)."""
        key = tuple((id(x), len(x)) for x in (self.rocks, self.mushrooms, self.ferns))
        if getattr(self, "_box_key", None) != key:
            e = 1e-6
            out = [
                (
                    r.x - r.rx - e,
                    r.x + r.rx + e,
                    r.y - r.ry - e,
                    r.y + r.ry + e,
                    -r.h - e,
                    r.h + e,
                    0,
                    r,
                )
                for r in self.rocks
            ]
            for m in self.mushrooms:
                q = max(m.stem_r, m.cap_r) + e
                out.append((m.x - q, m.x + q, m.y - q, m.y + q, -e, m.cap_z + m.cap_th + e, 1, m))
            for f in self.ferns:
                q = max(f.length, f.width) + e
                out.append((f.x - q, f.x + q, f.y - q, f.y + q, f.z - e, f.z + e, 2, f))
            self._box_list, self._box_key = out, key
        return self._box_list

    # ---- navigation helpers ----------------------------------------------------------------
    def obstacle_push(self, p, margin: float = 1.0) -> np.ndarray:
        """A horizontal push out of rock footprints and stems (for walkers on the ground)."""
        push = np.zeros(2)
        for r in self.rocks:
            dx, dy = p[0] - r.x, p[1] - r.y
            q = math.hypot(dx / (r.rx + margin), dy / (r.ry + margin))
            if q < 1.0 and q > 1e-9:
                push += np.array([dx, dy]) / max(math.hypot(dx, dy), 1e-9) * (1.0 - q) * 4.0
        for m in self.mushrooms:
            dx, dy = p[0] - m.x, p[1] - m.y
            d = math.hypot(dx, dy)
            if d < m.stem_r + margin and d > 1e-9:
                push += np.array([dx, dy]) / d * (m.stem_r + margin - d) * 4.0
        return push

    def _solids(self) -> list:
        """Bounding boxes of every solid collider (cached like _boxes)."""
        key = tuple((id(x), len(x)) for x in (self.rocks, self.mushrooms, self.ferns))
        if getattr(self, "_solid_key", None) != key:
            out = [(r.x - r.rx, r.x + r.rx, r.y - r.ry, r.y + r.ry, r.h, 0, r) for r in self.rocks]
            for m in self.mushrooms:
                q = max(m.stem_r, m.cap_r)
                top = m.cap_z + CAP_DOME * m.cap_th
                out.append((m.x - q, m.x + q, m.y - q, m.y + q, top, 1, m))
            for f in self.ferns:
                q = max(f.length, f.width)
                out.append((f.x - q, f.x + q, f.y - q, f.y + q, f.z + 0.4 + LEAF_HALF, 2, f))
            self._solid_list, self._solid_key = out, key
        return self._solid_list

    def max_top(self) -> float:
        """Height of the highest prop (nothing to hit above it)."""
        return max((b[4] for b in self._solids()), default=0.0)

    def penetration(self, c, rad: float, prev=None) -> tuple[float, str, tuple | None]:
        """Deepest overlap of a sphere (centre c, radius rad) with any prop: (depth mm, kind,
        push vector out). kind is rock / stem / cap / fern_stalk / fern_leaf, '' if clear."""
        x, y, z = float(c[0]), float(c[1]), float(c[2])
        best, kind, vec = 0.0, "", None
        for x0, x1, y0, y1, top, k, o in self._solids():
            if x < x0 - rad or x > x1 + rad or y < y0 - rad or y > y1 + rad or z > top + rad:
                continue
            if k == 0:
                v, name = _push_rock(o, (x, y, z), rad), "rock"
            else:
                q = (x, y, z)
                hit = _push_mushroom(o, q, rad) if k == 1 else _push_fern(o, q, rad, prev)
                v, name = hit if hit is not None else (None, "")
            if v is not None:
                dep = math.sqrt(_n2(v))
                if dep > best:
                    best, kind, vec = dep, name, v
        return best, kind, vec

    def push_out(self, c, rad: float, prev=None, iters: int = 4) -> tuple[np.ndarray, float]:
        """Move a sphere centre out of every prop (deepest first, a few passes). Returns the new
        centre and the total distance pushed (0 = was clear)."""
        p = np.array(c, float)
        moved = 0.0
        for _ in range(iters):
            dep, _, v = self.penetration(p, rad, prev)
            if v is None or dep < 1e-9:
                break
            p[0] += v[0]
            p[1] += v[1]
            p[2] += v[2]
            moved += dep
        return p, moved

    def shelter_spots(self) -> list[np.ndarray]:
        """Resting points under cover: beside each mushroom stem, under each leaf."""
        out = []
        for m in self.mushrooms:
            if m.cap_z < 14.0:  # only low caps hide a fly
                ang = 0.7
                rr = m.stem_r + 0.45 * (0.8 * m.cap_r - m.stem_r)
                out.append(np.array([m.x + rr * math.cos(ang), m.y + rr * math.sin(ang), 0.0]))
        for f in self.ferns:  # beside the stalk (inside it the fly was trapped), under the arch
            off = 0.35 * f.width
            out.append(np.array([f.x - off * math.sin(f.yaw), f.y + off * math.cos(f.yaw), 0.0]))
        return [s for s in out if self.sheltered(s) and not self.in_rock(s, margin=1.0)]

    def perches(self) -> list[np.ndarray]:
        return [r.top for r in self.rocks]

    def describe(self) -> dict:
        return {
            "radius": self.radius,
            "rocks": [r.__dict__ for r in self.rocks],
            "mushrooms": [m.__dict__ for m in self.mushrooms],
            "ferns": [f.__dict__ for f in self.ferns],
            "food": self.food,
        }


# ---- solid colliders (Gate 2.5) ------------------------------------------------------------
def leaf_z(f: Fern, x: float, y: float) -> float | None:
    """Height of the arched fern blade above (x, y), as the client draws it (highest in the
    middle, drooping to the ground towards the tips), or None outside the blade."""
    dx, dy = x - f.x, y - f.y
    c, s = math.cos(f.yaw), math.sin(f.yaw)
    u = (c * dx + s * dy) / f.length
    if abs(u) >= 1.0:
        return None
    e = f.width * math.sqrt(1.0 - u * u)
    v = abs(-s * dx + c * dy)
    if v >= e:
        return None
    return f.z * (1.0 - 1.6 * u * u) + 0.4 * v / e


def _push_rock(r: Rock, c, rad: float):
    """Push (vector) of a sphere out of a rock's upper half-ellipsoid, grown by rad (ray from
    the centre on the ground), or None if clear."""
    dx, dy, dz = c[0] - r.x, c[1] - r.y, max(c[2], 0.0)
    q2 = (dx / (r.rx + rad)) ** 2 + (dy / (r.ry + rad)) ** 2 + (dz / (r.h + rad)) ** 2
    if q2 >= 1.0:
        return None
    q = math.sqrt(q2)
    if q < 1e-6:
        return (0.0, 0.0, r.h + rad - dz)
    k = 1.0 / q - 1.0
    return (dx * k, dy * k, dz * k + (dz - c[2]))


def _push_mushroom(m: Mushroom, c, rad: float):
    dx, dy = c[0] - m.x, c[1] - m.y
    d = math.hypot(dx, dy)
    z = c[2]
    best = None
    # stem
    if d < m.stem_r + rad and z < m.cap_z:
        k = (m.stem_r + rad - d) / max(d, 1e-9)
        best = (dx * k, dy * k, 0.0) if d > 1e-9 else (m.stem_r + rad, 0.0, 0.0)
    name = "stem"
    # cap: dome above the underside, a thin solid gill layer below it
    dome = CAP_DOME * m.cap_th
    if z >= m.cap_z:
        q2 = (d / (m.cap_r + rad)) ** 2 + ((z - m.cap_z) / (dome + rad)) ** 2
        if q2 < 1.0:
            q = math.sqrt(q2)
            if q < 1e-6:
                cand = (0.0, 0.0, dome + rad)
            else:
                k = 1.0 / q - 1.0
                cand = (dx * k, dy * k, (z - m.cap_z) * k)
            if best is None or _n2(cand) > _n2(best):
                best, name = cand, "cap"
    elif z > m.cap_z - CAP_UNDER - rad and d < m.cap_r + rad:
        down = z - (m.cap_z - CAP_UNDER - rad)
        out = m.cap_r + rad - d
        if down <= out:
            cand = (0.0, 0.0, -down)
        else:
            k = out / max(d, 1e-9)
            cand = (dx * k, dy * k, 0.0)
        if best is None or _n2(cand) > _n2(best):
            best, name = cand, "cap"
    return (best, name) if best is not None else None


def _push_fern(f: Fern, c, rad: float, prev):
    dx, dy = c[0] - f.x, c[1] - f.y
    d = math.hypot(dx, dy)
    if d < FERN_STALK_R + rad and c[2] < f.z:
        k = (FERN_STALK_R + rad - d) / max(d, 1e-9)
        v = (dx * k, dy * k, 0.0) if d > 1e-9 else (FERN_STALK_R + rad, 0.0, 0.0)
        return v, "fern_stalk"
    zl = leaf_z(f, c[0], c[1])
    if zl is None or zl < LEAF_MIN_Z:
        return None
    gap = c[2] - zl
    th = LEAF_HALF + rad
    if abs(gap) >= th:
        return None
    above = gap >= 0.0
    if prev is not None:  # stay on the side it came from (a thin blade is never crossed)
        zp = leaf_z(f, prev[0], prev[1])
        if zp is not None:
            above = prev[2] >= zp
    return (0.0, 0.0, (th - gap) if above else (-th - gap)), "fern_leaf"


def _n2(v) -> float:
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]


# ---- segment tests -----------------------------------------------------------------------
def _seg_ellipsoid(a, b, r: Rock) -> bool:
    """Upper half-ellipsoid of a rock (centre on the ground); ignore grazing ends."""
    pa = ((a[0] - r.x) / r.rx, (a[1] - r.y) / r.ry, a[2] / r.h)
    pb = ((b[0] - r.x) / r.rx, (b[1] - r.y) / r.ry, b[2] / r.h)
    d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
    aa = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    if aa < 1e-12:
        return False
    bb = 2 * (pa[0] * d[0] + pa[1] * d[1] + pa[2] * d[2])
    cc = pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2] - 1.0
    disc = bb * bb - 4 * aa * cc
    if disc <= 0:
        return False
    sq = math.sqrt(disc)
    lo, hi = max((-bb - sq) / (2 * aa), 0.02), min((-bb + sq) / (2 * aa), 0.98)
    if lo >= hi:
        return False
    tm = 0.5 * (lo + hi)
    return a[2] + tm * (b[2] - a[2]) > 0.0


def _seg_vcyl(a, b, x, y, r, top) -> bool:
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    fx, fy = a[0] - x, a[1] - y
    aa = d[0] ** 2 + d[1] ** 2
    if aa < 1e-12:
        return False
    t = -(fx * d[0] + fy * d[1]) / aa
    t = min(max(t, 0.02), 0.98)
    px, py, pz = fx + t * d[0], fy + t * d[1], a[2] + t * d[2]
    return px * px + py * py < r * r and 0.0 <= pz <= top


def _seg_slab(a, b, x, y, r, z0, z1) -> bool:
    for z in (z0, 0.5 * (z0 + z1), z1):
        dz = b[2] - a[2]
        if abs(dz) < 1e-12:
            continue
        t = (z - a[2]) / dz
        if 0.02 < t < 0.98:
            px, py = a[0] + t * (b[0] - a[0]) - x, a[1] + t * (b[1] - a[1]) - y
            if px * px + py * py < r * r:
                return True
    return False


def _seg_leaf(a, b, f: Fern) -> bool:
    dz = b[2] - a[2]
    if abs(dz) < 1e-12:
        return False
    t = (f.z - a[2]) / dz
    if not 0.02 < t < 0.98:
        return False
    px, py = a[0] + t * (b[0] - a[0]) - f.x, a[1] + t * (b[1] - a[1]) - f.y
    c, s = math.cos(f.yaw), math.sin(f.yaw)
    u, v = c * px + s * py, -s * px + c * py
    return (u / f.length) ** 2 + (v / f.width) ** 2 < 1.0


def default_arena(seed: int = 7) -> Arena:
    """A hand-laid clearing (deterministic)."""
    rocks = [
        Rock(-45, 30, 14, 11, 9),
        Rock(38, -42, 17, 13, 12),
        Rock(62, 40, 10, 9, 7),
        Rock(-70, -35, 12, 15, 10),
    ]
    mushrooms = [
        Mushroom(-20, -55, 2.2, 9.0, 13, 3.5, glow=True),
        Mushroom(15, 55, 2.6, 11.0, 15, 4.0, glow=True),
        Mushroom(-62, 5, 3.0, 26.0, 22, 6.0),
        Mushroom(75, -5, 1.8, 7.5, 10, 3.0, glow=True),
        Mushroom(5, -20, 3.4, 34.0, 26, 7.0),
    ]
    ferns = [
        Fern(-35, 70, 0.6, 16, 6, 4.5),
        Fern(50, 75, -0.9, 14, 5, 4.0),
        Fern(-85, 50, 1.4, 13, 5, 4.0),
        Fern(85, -55, 0.3, 15, 6, 5.0),
    ]
    rng = np.random.default_rng(seed)
    food = [(float(x), float(y)) for x, y in rng.uniform(-80, 80, (8, 2))]
    a = Arena(rocks=rocks, mushrooms=mushrooms, ferns=ferns)
    a.food = [f for f in food if not a.sheltered((f[0], f[1], 0.0))]
    return a
