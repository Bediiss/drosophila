"""Sandbox Step 1.5: never inside rocks, stuck recovery, voluntary flight, landing on rocks,
spider searching cover at night, attack-now on a hidden fly, the peek rule, labels."""

import math

import numpy as np
import pytest

from drosophila.world.arena import Arena, Fern, Mushroom, Rock, default_arena
from drosophila.world.creatures import SPIDER_R, Fly, Spider, fly_label, seen_theta


def test_respawns_never_land_inside_rocks():
    a = default_arena()
    sp = Spider(p=np.array([0.0, 0.0, 0.0]))
    for seed in range(200):
        f = Fly(rng=np.random.default_rng(seed))
        f.respawn(1000.0, a, sp)
        assert not a.in_rock(f.p, margin=0.5), f.p
        assert a.sheltered(f.p) and f.mode == "rest"


def test_free_ground_is_outside_every_rock_and_stem():
    a = default_arena()
    rng = np.random.default_rng(0)
    for p in rng.uniform(-110, 110, (500, 2)):
        q = a.free_ground([p[0], p[1], 0.0])
        assert not a.in_rock(q, margin=1.5)
        assert all(math.hypot(q[0] - m.x, q[1] - m.y) > m.stem_r + 1.5 for m in a.mushrooms)


def test_fly_walks_around_a_rock_or_flies_clear_never_spins():
    a = Arena(rocks=[Rock(0, 0, 15, 15, 10)], mushrooms=[], ferns=[], food=[])
    f = Fly(p=np.array([-25.0, 0.3, 0.0]), yaw=0.0, rng=np.random.default_rng(1))
    f.goal = np.array([25.0, 0.0, 0.0])  # straight through the rock
    f.set("walk", 0.0)
    sp = Spider(p=np.array([500.0, 500.0, 0.0]))
    t, reached, flew, longest, since = 0.0, False, False, 0.0, 0.0
    while t < 20000.0 and not (reached or flew):
        f.step(t, 1.0, a, True, sp)
        assert not a.in_rock(f.p)
        reached |= bool(np.linalg.norm(f.p[:2] - np.array([25.0, 0.0])) < 1.5)
        flew |= f.mode == "flight"
        longest = max(longest, t - since) if f.mode == "walk" else longest
        since = since if f.mode == "walk" else t
        t += 1.0
    assert reached or flew  # around the rock on foot, or over it
    assert longest < 15000.0  # never walking in circles


def test_stuck_fly_flies_clear():
    a = Arena(rocks=[Rock(0, 0, 15, 15, 10)], mushrooms=[], ferns=[], food=[])
    f = Fly(p=np.array([-16.5, 0.0, 0.0]), yaw=0.0, rng=np.random.default_rng(1))
    f.goal = np.array([0.0, 0.0, 0.0])  # unreachable: the rock's centre, at ground level
    f.set("walk", 0.0)
    sp = Spider(p=np.array([500.0, 500.0, 0.0]))
    t, flew = 0.0, False
    while t < 4000.0:
        f.step(t, 1.0, a, True, sp)
        flew |= f.mode == "flight"
        t += 1.0
    assert flew


def test_voluntary_flights_happen_by_day_and_are_not_escapes():
    a = default_arena()
    f = Fly(p=a.free_ground([10.0, 10.0, 0.0]), rng=np.random.default_rng(3))
    sp = Spider(p=np.array([500.0, 500.0, 0.0]))
    t, flights = 0.0, 0
    prev = f.mode
    while t < 120000.0:
        f.step(t, 5.0, a, True, sp)
        if f.mode == "flight" and prev != "flight":
            flights += 1
            assert not f.escape
            assert fly_label(f.mode, f.escape, False, False) == "Voluntary Flight"
        prev = f.mode
        t += 5.0
    assert flights >= 3


def test_ballistic_landing_on_a_rock_lands_on_top():
    a = Arena(rocks=[Rock(0, 0, 15, 15, 10)], mushrooms=[], ferns=[], food=[])
    f = Fly(p=np.array([-2.0, 0.0, 12.0]))
    f.v = np.array([0.02, 0.0, -0.05])
    f.set("ballistic", 0.0)
    sp = Spider(p=np.array([500.0, 500.0, 0.0]))
    t = 0.0
    while f.mode == "ballistic" and t < 2000:
        f.step(t, 1.0, a, True, sp)
        t += 1.0
    assert f.mode != "ballistic"
    assert f.p[2] == pytest.approx(a.rock_z(a.rocks[0], f.p), abs=1e-6) and f.p[2] > 9.0


def test_spider_searches_cover_at_night():
    a = default_arena()
    f = Fly(rng=np.random.default_rng(0))
    f.respawn(0.0, a, Spider(p=np.array([500.0, 0.0, 0.0])))
    sp = Spider(p=np.array([60.0, -80.0, 0.0]), rng=np.random.default_rng(4))
    t, searched = 0.0, False
    while t < 60000.0 and not searched:
        sp.step(t, 5.0, f, a, False)
        searched = sp.mode == "search"
        t += 5.0
    assert searched and sp.label == "Searching Cover"


@pytest.mark.parametrize("cover", ["mushroom", "fern"])
def test_attack_now_reaches_a_hidden_fly(cover):
    a = Arena(
        rocks=[],
        mushrooms=[Mushroom(0, 0, 2.0, 9.0, 13, 3.5)] if cover == "mushroom" else [],
        ferns=[Fern(0, 0, 0.0, 15, 6, 4.5)] if cover == "fern" else [],
        food=[],
    )
    f = Fly(p=np.array([4.0, 0.5, 0.0]), yaw=0.4)
    assert a.sheltered(f.p)
    sp = Spider(rng=np.random.default_rng(1))
    sp.attack_now(100.0, f, a)
    assert sp.mode == "crouch"
    th, why = seen_theta(f.eye, f.yaw, sp.centre, SPIDER_R, a)
    assert why == "visible" and th > 15.0  # the fly sees the spider peeking in at the rim
    assert sp.sees(f, a, False)  # and the spider sees the fly, at night


def test_cover_hides_from_afar_but_not_from_the_rim():
    a = Arena(rocks=[], mushrooms=[Mushroom(0, 0, 2.0, 9.0, 13, 3.5)], ferns=[], food=[])
    inside = np.array([5.0, 0.0, 0.8])
    assert a.blocked(inside, np.array([40.0, 0.0, 2.5]))  # far away: hidden
    assert not a.blocked(inside, np.array([15.0, 0.0, 2.5]))  # at the rim, low: seen


def test_state_labels():
    assert fly_label("prep", True, False, False) == "GF Escape Launch"
    assert fly_label("flight", True, False, False) == "GF Escape Flight"
    assert fly_label("rest", False, True, False) == "Hiding"
    assert fly_label("forage", False, False, False) == "Foraging"
