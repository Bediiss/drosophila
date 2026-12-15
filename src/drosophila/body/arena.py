"""3D arena decorations for the body (3D phase 1): visible threats and cameras.

Threats are mocap spheres with collisions switched off (contype = conaffinity = 0): they never
touch the fly, and the physics is the same as without them (the body's weight is the fly's own).
Contact and clearance are computed geometrically (`body.threat3d`).
Phase 2: static boxes that do collide with the fly ("substrate": perches, slopes, which the fly
stands on; "obstacle": a ceiling), a spawn pose, and more cameras (scenes in `body.scenes`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PARK = (0.0, 0.0, -1000.0)  # where threats wait, far below the ground and out of view


@dataclass(frozen=True)
class SphereThreat:
    name: str
    radius_mm: float
    rgba: tuple[float, float, float, float] = (0.08, 0.08, 0.1, 1.0)


@dataclass(frozen=True)
class Box:
    """A static box that collides with the fly (contact pairs like the ground's)."""

    name: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    role: str = "substrate"  # "substrate" (stood on, landed on) or "obstacle"
    rgba: tuple[float, float, float, float] = (0.55, 0.45, 0.35, 1.0)


@dataclass(frozen=True)
class FixedCamera:
    """A world-fixed camera at `pos` looking at `lookat` (mm). `up` is the world direction that
    should point up in the image (z by default; give another one for a top-down view)."""

    name: str
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    fovy: float = 45.0
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def xyaxes(self) -> tuple[float, ...]:
        f = np.asarray(self.lookat, float) - np.asarray(self.pos, float)
        f /= np.linalg.norm(f)
        x = np.cross(f, np.asarray(self.up, float))
        x /= np.linalg.norm(x)
        y = np.cross(x, f)
        return tuple(float(v) for v in (*x, *y))


@dataclass
class ArenaConfig:
    threats: list[SphereThreat] = field(default_factory=list)
    cameras: list[FixedCamera] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    spawn_pos: tuple[float, float, float] = (0.0, 0.0, 0.7)  # FlyGym's flat-ground default
    spawn_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    _mocap: dict[str, int] = field(default_factory=dict, repr=False)
    substrate_geoms: set = field(default_factory=set, repr=False)
    obstacle_geoms: set = field(default_factory=set, repr=False)

    def add_surfaces(self, world) -> None:
        """Add the boxes to a FlyGym world *before* the fly is attached: FlyGym then creates
        fly-box contact pairs, as for the ground plane."""
        import mujoco as mj

        for bx in self.boxes:
            g = world.mjcf_root.worldbody.add_geom(
                name=bx.name,
                type=mj.mjtGeom.mjGEOM_BOX,
                size=list(bx.half_size),
                pos=list(bx.pos),
                quat=list(bx.quat),
                rgba=list(bx.rgba),
                contype=0,
                conaffinity=0,
            )
            world.ground_geoms.append(g)

    def decorate(self, spec) -> None:
        """Add threats and cameras to the world's MjSpec (before compiling)."""
        import mujoco as mj

        for th in self.threats:
            body = spec.worldbody.add_body(name=th.name, mocap=True, pos=PARK)
            body.add_geom(
                name=f"{th.name}_geom",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[th.radius_mm, 0.0, 0.0],
                rgba=list(th.rgba),
                contype=0,
                conaffinity=0,
                density=0.0,
                mass=0.0,
                group=0,
            )
        for cam in self.cameras:
            spec.worldbody.add_camera(
                name=cam.name, pos=list(cam.pos), fovy=cam.fovy, xyaxes=list(cam.xyaxes())
            )

    def bind(self, model) -> None:
        """Look up mocap indices in the compiled model."""
        import mujoco as mj

        for th in self.threats:
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, th.name)
            self._mocap[th.name] = int(model.body_mocapid[bid])
        floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ground_plane")
        self.substrate_geoms = {floor} | {
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, b.name)
            for b in self.boxes
            if b.role == "substrate"
        }
        self.obstacle_geoms = {
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, b.name)
            for b in self.boxes
            if b.role == "obstacle"
        }

    @property
    def has_surfaces(self) -> bool:
        return bool(self.boxes)

    def touching(self, data, geoms: set) -> bool:
        """Is any contact active with one of these geoms? (All contacts in the model are
        fly-vs-world pairs, so this is "the fly touches them".)"""
        n = data.ncon
        if n == 0:
            return False
        g = data.contact.geom[:n]
        return bool(np.isin(g, list(geoms)).any())

    def place(self, data, name: str, xyz) -> None:
        data.mocap_pos[self._mocap[name]] = xyz

    def park(self, data) -> None:
        for name in self._mocap:
            data.mocap_pos[self._mocap[name]] = PARK


def three_quarter_camera(
    target,
    distance_mm: float = 28.0,
    azimuth_deg: float = -50.0,
    elevation_deg: float = 22.0,
    ahead_mm: float = 6.0,
    name: str = "cam34",
    fovy: float = 50.0,
) -> FixedCamera:
    """A 3/4 side view of the fly at `target` (mm), aimed `ahead_mm` in front of it (+x) so the
    approach, the takeoff and the clearance are all in frame. Azimuth from +x towards -y."""
    t = np.asarray(target, float) + np.array([ahead_mm, 0.0, 0.0])
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    pos = t + distance_mm * np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    )
    return FixedCamera(name, tuple(pos), tuple(t), fovy)
