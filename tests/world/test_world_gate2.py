"""Sandbox Gate 2: strike profile (silhouette, braking grab), talon catch, strike timing and the
pacing rule. Game levers only; the brain is never touched (no data or numba needed)."""

import math

import numpy as np
import pytest

from drosophila.world.arena import Arena
from drosophila.world.creatures import (
    BIRD_GRAB_MS,
    SPIDER_BRAKE_DEG,
    SPIDER_GRAB_MS,
    SPIDER_LOOM_R,
    SPIDER_R,
    STRIKE_DIST,
    TALON_DROP,
    Bird,
    Fly,
    Spider,
    bird_touching,
    grab_speed,
    touching,
)
from drosophila.world.sim import World

EMPTY = Arena(rocks=[], mushrooms=[], ferns=[], food=[])


def test_grab_speed_is_full_until_the_brake_angle_then_reaches_contact_in_grab_ms():
    v, r, rc = 0.5, 8.0, 5.0
    d_brake = r / math.sin(math.radians(40.0) / 2)
    assert grab_speed(v, d_brake + 1.0, r, rc, 40.0, 100.0) == v
    slow = grab_speed(v, d_brake - 1.0, r, rc, 40.0, 100.0)
    assert slow == pytest.approx((d_brake - rc) / 100.0)
    assert grab_speed(v, d_brake - 1.0, r, rc, 40.0, 0.0) == v  # 0 = no braking


def test_spider_strike_grows_its_silhouette_and_brakes_for_the_grab():
    fly = Fly(p=np.zeros(3), yaw=0.0)
    fly.set("idle", 0.0)
    fly.timer = 1e12
    sp = Spider(p=np.array([STRIKE_DIST - 2.0, 0.0, 0.0]), yaw=math.pi)
    sp.set("crouch", 0.0)
    t, radii, t_brake = 0.0, [], None
    while not touching(fly, sp) and t < 2000.0:
        sp.step(t, 0.1, fly, EMPTY, True)
        t += 0.1
        if sp.mode == "lunge":
            radii.append(sp.loom_r)
            d = float(np.linalg.norm(sp.centre - fly.eye))
            if t_brake is None and 2 * math.degrees(math.asin(sp.loom_r / d)) >= SPIDER_BRAKE_DEG:
                t_brake = t
    assert touching(fly, sp)
    assert radii[0] < SPIDER_LOOM_R and max(radii) == pytest.approx(SPIDER_LOOM_R)
    assert SPIDER_LOOM_R > SPIDER_R  # the silhouette is larger than the body sphere
    assert t - t_brake == pytest.approx(SPIDER_GRAB_MS, rel=0.25)  # braked, then the grab


def test_bird_catches_with_its_talons_not_its_body():
    fly = Fly(p=np.zeros(3))
    b = Bird(mode="dive")
    b.p = fly.p + np.array([0.0, 0.0, 0.5 + TALON_DROP])  # talons on the fly
    assert bird_touching(fly, b)
    b.p = fly.p + np.array([6.0, 0.0, 0.5])  # body sphere brushes the fly from the side
    assert not bird_touching(fly, b)


def test_bird_dive_aims_its_talons_and_flares_before_contact():
    fly = Fly(p=np.zeros(3), yaw=0.0)
    fly.set("idle", 0.0)
    b = Bird(rng=np.random.default_rng(0))
    b.swoop_now(0.0, fly)
    t = 0.0
    while not bird_touching(fly, b) and b.mode == "dive" and t < 5000.0:
        b.step(t, 0.1, fly, EMPTY, True)
        t += 0.1
    assert bird_touching(fly, b)
    assert BIRD_GRAB_MS > 0 and b.p[2] == pytest.approx(0.5 + TALON_DROP, abs=3.0)


def test_spider_in_range_holds_until_the_fly_could_see_it():
    fly = Fly(p=np.zeros(3), yaw=math.pi)  # facing away: the spider is in its blind spot
    fly.set("idle", 0.0)
    fly.timer = 1e12
    sp = Spider(p=np.array([STRIKE_DIST - 5.0, 0.0, 0.0]), yaw=math.pi)
    sp.set("stalk", 0.0)
    sp.step(0.0, 1.0, fly, EMPTY, True)
    assert sp.mode == "stalk"  # holding, unseen
    fly.yaw = 0.0  # the fly turns towards it
    sp.step(1.0, 1.0, fly, EMPTY, True)
    assert sp.mode == "crouch"


class _Brain:
    n, dt = 16, 0.1

    def __init__(self):
        self.gf = np.array([0])
        self.cells = {"GF": [0], "TTMn": [1], "PSI": [2], "DLMn": [3]}
        self.step = 0

    def tick(self, th):
        from types import SimpleNamespace

        self.step += len(th)
        z = np.zeros((len(th), 2))
        return SimpleNamespace(spikes=np.zeros((0, 2), np.int64), v_gf=z, rates=z)


def test_pacing_calls_the_bird_back_after_a_quiet_spell():
    from drosophila.world import sim

    w = World(_Brain(), arena=EMPTY)
    w.bird.next_visit = 1e12  # would stay away
    w.spider.sated_until = 1e12  # and the spider is not hunting
    while w.t < sim.PACE_MS + 50.0:
        w.step(w.tick_size())
    assert w.bird.mode != "away"
