"""Sandbox world: vision (field of view, occlusion, shelter), escape kinematics, DVR, speed
schedule. Uses a stub brain, so no data or numba needed."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from drosophila.world.arena import Arena, Fern, Mushroom, Rock, default_arena
from drosophila.world.creatures import (
    LAUNCH_AZ_MAX,
    LAUNCH_EL_RANGE,
    SPIDER_LOOM_R,
    SPIDER_R,
    TAKEOFF_ELEV,
    TAKEOFF_SPEED,
    TTM_DELAY,
    TTM_TO_LIFTOFF,
    Fly,
    Spider,
    _arc_hits,
    seen_theta,
)
from drosophila.world.sim import DVR, FLAG, F, World

EMPTY = Arena(rocks=[], mushrooms=[], ferns=[])


def test_blind_spot_behind_the_fly():
    eye = np.array([0.0, 0.0, 1.0])
    for az, visible in (
        (0, True),
        (90, True),
        (145, True),
        (155, False),
        (180, False),
        (-160, False),
    ):
        c = eye + 30 * np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
        th, why = seen_theta(eye, 0.0, c, SPIDER_R, EMPTY)
        assert (th > 0) == visible, (az, why)
        if not visible:
            assert why == "blind"


def test_theta_is_the_exact_sphere_projection():
    th, _ = seen_theta(np.zeros(3), 0.0, np.array([8.0, 0.0, 0.0]), 4.0, EMPTY)
    assert th == pytest.approx(60.0)  # 2 asin(4/8)


def test_rock_occludes_and_shelter_hides_both_ways():
    a = Arena(
        rocks=[Rock(20, 0, 5, 5, 8)],
        mushrooms=[Mushroom(-40, 0, 2, 8, 12, 3)],
        ferns=[Fern(0, 40, 0.0, 10, 5, 4)],
    )
    eye = np.array([0.0, 0.0, 1.0])
    th, why = seen_theta(eye, 0.0, np.array([40.0, 0.0, 4.0]), SPIDER_R, a)
    assert th == 0 and why == "occluded"
    under_cap = np.array([-38.0, 0.0, 0.5])
    assert a.sheltered(under_cap)
    assert a.blocked(under_cap, np.array([-38.0, 30.0, 4.0]))  # in -> out
    assert a.blocked(np.array([-38.0, 30.0, 4.0]), under_cap)  # out -> in
    under_leaf = np.array([0.0, 40.0, 0.5])
    assert a.sheltered(under_leaf) and a.blocked(under_leaf, np.array([30.0, 40.0, 4.0]))


def test_default_arena_has_cover_and_perches():
    a = default_arena()
    assert len(a.shelter_spots()) >= 4 and len(a.perches()) >= 3
    assert all(a.sheltered(s) for s in a.shelter_spots())


def test_escape_launch_is_the_calibrated_arc_away_from_the_threat():
    fly = Fly(p=np.array([0.0, 0.0, 0.0]), yaw=0.0)
    sp = Spider(p=np.array([30.0, 0.0, 0.0]))
    fly.ttm(100.0, sp.p)
    assert fly.mode == "prep" and fly.t_lift == pytest.approx(100.0 + TTM_DELAY + TTM_TO_LIFTOFF)
    t = 100.0
    while fly.mode == "prep":
        fly.step(t, 0.1, EMPTY, True, sp)
        t += 0.1
    speed = float(np.linalg.norm(fly.v))
    assert speed == pytest.approx(TAKEOFF_SPEED)  # the calibrated launch speed
    el = math.asin(fly.v[2] / speed)
    assert LAUNCH_EL_RANGE[0] - 1e-9 <= el <= LAUNCH_EL_RANGE[1] + 1e-9  # scattered round 65 deg
    az = math.atan2(fly.v[1], fly.v[0])
    assert abs(abs(az) - math.pi) <= LAUNCH_AZ_MAX + 1e-9  # away from the spider (at +x)


def test_launch_scatter_is_centred_away_and_varies():
    sp = Spider(p=np.array([30.0, 0.0, 0.0]))
    az, el = [], []
    for seed in range(200):
        fly = Fly(p=np.array([0.0, 0.0, 0.0]), rng=np.random.default_rng(seed))
        fly.ttm(0.0, sp.p, EMPTY)
        az.append(math.degrees(abs(fly.escape_dir)) - 180.0)  # 0 = straight away
        el.append(math.degrees(fly.escape_elev))
    az, el = np.abs(az), np.array(el)
    assert np.median(az) < 30.0 and az.max() > 25.0  # mostly away, but not one template
    assert abs(el.mean() - math.degrees(TAKEOFF_ELEV)) < 2.0 and el.std() > 4.0


def test_launch_is_biased_clear_of_a_rock_in_the_way():
    rock = Arena(rocks=[Rock(-12.0, 0.0, 8.0, 8.0, 14.0)], mushrooms=[], ferns=[])
    sp = Spider(p=np.array([30.0, 0.0, 0.0]))
    clear = 0
    for seed in range(50):
        fly = Fly(p=np.array([0.0, 0.0, 0.0]), rng=np.random.default_rng(seed))
        fly.ttm(0.0, sp.p, rock)
        clear += _arc_hits(fly.p, fly.escape_dir, fly.escape_elev, rock) == 0
    assert clear >= 40  # the away direction is blocked; most launches find a gap beside it


def test_spider_lunge_speed_follows_r_over_v():
    s = Spider(lunge_rv_ms=20.0)
    assert s.lunge_speed == pytest.approx(SPIDER_LOOM_R / 20.0)  # r/v of the silhouette


def test_dvr_ring_window_and_gf_marks():
    d = DVR(n_neurons=16, seconds=0.05)  # 50 frames
    for k in range(1, 121):
        row = np.zeros(len(F))
        row[F["t"]] = float(k)
        row[F["flags"]] = FLAG["gf"] if k in (30, 90, 110) else 0
        spiked = np.zeros(16, bool)
        spiked[k % 16] = True
        d.push(row, spiked)
    assert d.span == (71.0, 120.0)
    assert d.gf_marks() == [90.0, 110.0]  # 30 has left the buffer
    w = d.window(100.0, 10)
    assert w[0, F["t"]] == 91.0 and w[-1, F["t"]] == 100.0
    assert set(d.spikes_between(100.0, 103.0).tolist()) == {101 % 16, 102 % 16, 103 % 16}


class StubBrain:
    """Same interface as RealtimeBrain; no network (theta in, nothing out)."""

    n, dt = 32, 0.1

    def __init__(self):
        self.gf = np.array([0, 1])
        self.cells = {"GF": [0, 1], "TTMn": [2, 3], "PSI": [4, 5], "DLMn": [6, 7]}
        self.lc4, self.lplc2 = [8, 9], [10, 11]
        self.step = 0
        self.thetas = []

    def tick(self, th):
        th = np.asarray(th, float)
        self.thetas.extend(th.tolist())
        self.step += len(th)
        return SimpleNamespace(
            spikes=np.zeros((0, 2), np.int64),
            v_gf=np.zeros((len(th), 2)),
            rates=np.zeros((len(th), 2)),
        )


@pytest.mark.parametrize("dt", [0.1, 1.0, 5.0])
def test_world_records_one_dvr_frame_per_ms_whatever_the_step(dt):
    brain = StubBrain()
    w = World(brain)
    for _ in range(int(round(50 / dt))):
        w.step(dt)
    rows = w.dvr.window(w.t, 1000)
    assert len(rows) == 50
    assert np.allclose(np.diff(rows[:, F["t"]]), 1.0)
    assert len(brain.thetas) == 500  # the brain always steps every 0.1 ms


def test_auto_bullet_time_slows_then_eases_back():
    from drosophila.world.server import BULLET_EASE_MS, BULLET_MS, BULLET_SPEED, Runner

    w = World(StubBrain())
    r = Runner(w)
    r.speed = 1.0
    w.t = 100.0
    r._on_gf(100.0)
    assert r.effective_speed() == BULLET_SPEED
    w.t = 100.0 + BULLET_MS + BULLET_EASE_MS / 2
    assert BULLET_SPEED < r.effective_speed() < 1.0
    w.t = 100.0 + BULLET_MS + BULLET_EASE_MS + 1
    assert r.effective_speed() == 1.0
    r.auto_bullet = False
    r._on_gf(w.t)
    assert r.effective_speed() == 1.0
