"""3D phase 2 scenes: perch, 30 deg slope, ceiling over the perch, rolling sphere on the floor.

Each scene is an `ArenaConfig` (boxes that collide with the fly, a spawn pose, one threat
sphere, two cameras for the composite clips) plus how the threat is aimed:

- **perch**: a 12 mm high, narrow ledge (x in [-3, 2] mm). Head-on sphere aimed at the eye
  (13.2 mm up), so an r = 5 mm sphere stays clear of the floor (phase-1 geometry).
- **slope**: a 30 deg incline, the fly facing downhill (nose 30 deg down), its surface 20 mm up
  at the fly. Level head-on sphere aimed at the eye: ahead of the fly the surface falls away.
- **ceiling**: the perch plus a translucent slab 6.5 mm above the perch top (about 4.7 mm above
  the fly's back) over the ledge and the space behind it (x in [-15, 4] mm): a real obstacle.
- **rolling**: flat floor; the sphere's centre runs at height r (it rolls on the floor),
  aimed at (eye x, eye y, r): a substrate approach, seen partly from above by the fly.

Near contact, a head-on sphere larger than the eye height must pass through the substrate in
front of the fly (it is kinematic); on the perch and slope this happens only within a few mm of
the fly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drosophila.body.arena import ArenaConfig, Box, FixedCamera, SphereThreat, three_quarter_camera
from drosophila.body.threat3d import THREAT

SCENES = ("perch", "slope", "ceiling", "rolling")
PERCH_H = 12.0  # mm
SLOPE_DEG = 30.0
SLOPE_Z = 20.0  # surface height at the fly
CEILING_GAP = 6.5  # ceiling bottom above the perch top
EYE_OFFSET = np.array([0.83, 0.0, 0.46])  # standing eye relative to the spawn point (flat)


def _quat_y(deg: float) -> tuple[float, float, float, float]:
    """Rotation about +y (positive = nose down for a fly facing +x)."""
    h = math.radians(deg) / 2
    return (math.cos(h), 0.0, math.sin(h), 0.0)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


@dataclass
class Scene:
    name: str
    label: str
    arena: ArenaConfig
    rolling: bool
    normal: np.ndarray  # substrate normal at the fly
    eye: np.ndarray  # approximate standing eye (for framing)
    cameras: tuple[str, str]  # composite clip: left, right


def top_camera(eye, name="top", height=34.0, ahead=4.0) -> FixedCamera:
    """Looking straight down; the fly's forward direction (+x) points up in the image."""
    tgt = np.asarray(eye) + np.array([ahead, 0.0, 0.0])
    return FixedCamera(
        name, tuple(tgt + np.array([0.0, 0.0, height])), tuple(tgt), 45.0, up=(1.0, 0.0, 0.0)
    )


def build_scene(name: str, r_mm: float = 5.0) -> Scene:
    if name not in SCENES:
        raise ValueError(f"unknown scene {name!r}; choose from {SCENES}")
    threat = [SphereThreat(THREAT, r_mm)]
    boxes: list[Box] = []
    normal = np.array([0.0, 0.0, 1.0])
    spawn = np.array([0.0, 0.0, 0.7])
    quat = (1.0, 0.0, 0.0, 0.0)
    if name in ("perch", "ceiling"):
        boxes.append(Box("perch", (-0.5, 0.0, PERCH_H / 2), (2.5, 4.0, PERCH_H / 2)))
        spawn = np.array([0.0, 0.0, PERCH_H + 0.7])
    if name == "ceiling":
        z = PERCH_H + CEILING_GAP + 0.5
        boxes.append(
            Box(
                "ceiling",
                (-5.5, 0.0, z),
                (9.5, 8.0, 0.5),
                role="obstacle",
                rgba=(0.35, 0.55, 0.75, 0.35),
            )
        )
    if name == "slope":
        rot = _rot_y(SLOPE_DEG)
        normal = rot @ np.array([0.0, 0.0, 1.0])
        surf = np.array([0.0, 0.0, SLOPE_Z])
        quat = _quat_y(SLOPE_DEG)
        boxes.append(Box("slope", tuple(surf - 1.0 * normal), (25.0, 12.0, 1.0), quat))
        spawn = surf + 0.7 * normal
        eye = spawn + rot @ EYE_OFFSET
    else:
        eye = spawn + EYE_OFFSET
    if name == "ceiling":
        cams = [
            three_quarter_camera(
                eye,
                distance_mm=30.0,
                azimuth_deg=-90.0,
                elevation_deg=6.0,
                ahead_mm=2.0,
                name="side",
                fovy=45.0,
            ),
            three_quarter_camera(
                eye,
                distance_mm=24.0,
                azimuth_deg=-60.0,
                elevation_deg=-8.0,
                ahead_mm=4.0,
                name="cam34",
                fovy=45.0,
            ),
        ]
        pair = ("side", "cam34")
    elif name == "slope":
        cams = [
            three_quarter_camera(
                eye,
                distance_mm=26.0,
                azimuth_deg=-85.0,
                elevation_deg=8.0,
                ahead_mm=4.0,
                name="side",
                fovy=45.0,
            ),
            top_camera(eye),
        ]
        pair = ("side", "top")
    else:
        cams = [
            three_quarter_camera(
                eye,
                distance_mm=24.0,
                azimuth_deg=-75.0,
                elevation_deg=18.0,
                ahead_mm=5.0,
                name="cam34",
                fovy=45.0,
            ),
            top_camera(eye),
        ]
        pair = ("cam34", "top")
    labels = {
        "perch": "elevated perch (12 mm), head-on sphere",
        "slope": "30 deg slope, facing downhill, head-on sphere",
        "ceiling": "perch with a ceiling 6.5 mm above it, head-on sphere",
        "rolling": "flat floor, rolling sphere (centre at height r): substrate approach",
    }
    arena = ArenaConfig(threat, cams, boxes, tuple(float(v) for v in spawn), quat)
    return Scene(name, labels[name], arena, name == "rolling", normal, eye, pair)
