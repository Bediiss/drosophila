"""Sandbox Gate 2.5: solid prop colliders, no clipping and no traps for the fly and the bird,
saccadic voluntary flight, scattered launches and varied panic escapes. Game controllers only;
the brain is never touched (no data or numba needed)."""

import math

import numpy as np

from drosophila.world.arena import Arena, Fern, Mushroom, Rock, default_arena, leaf_z
from drosophila.world.creatures import (
    BIRD_BODY_R,
    FLY_R,
    JINK_DEG,
    PANIC_MS,
    SACC_DEG,
    SACC_MS,
    Bird,
    Fly,
    Spider,
)

FAR_SPIDER = Spider(p=np.array([500.0, 500.0, 0.0]))


def fly_depth(a: Arena, f: Fly) -> float:
    return a.penetration(f.p + np.array([0.0, 0.0, FLY_R]), FLY_R)[0]


def test_colliders_match_the_drawn_props():
    rock, cap = Rock(0, 0, 10, 8, 6), Mushroom(40, 0, 2.0, 9.0, 12, 3.0)
    fern = Fern(-40, 0, 0.0, 15, 6, 4.5)
    a = Arena(rocks=[rock], mushrooms=[cap], ferns=[fern])
    assert a.penetration([0, 0, 3], 0.5)[1] == "rock"
    assert a.penetration([0, 0, 6.6], 0.5)[0] == 0.0  # standing on top
    assert a.penetration([40.5, 0, 4], 0.5)[1] == "stem"
    assert a.penetration([40 + 8, 0, 9.5], 0.5)[1] == "cap"  # inside the dome
    assert a.penetration([40 + 8, 0, 8.9], 0.5)[1] == "cap"  # the gills, from below
    assert a.penetration([40 + 8, 0, 7.0], 0.5)[0] == 0.0  # under the cap: free
    assert a.penetration([-40.3, 0, 1], 0.45)[1] == "fern_stalk"
    zl = leaf_z(fern, -40, 3)
    assert a.penetration([-40, 3, zl - 0.3], 0.45)[1] == "fern_leaf"
    # a blade is never crossed: pushed back to the side it came from
    below, _ = a.push_out([-40, 3, zl + 0.2], 0.45, prev=[-40, 3, zl - 1.5])
    above, _ = a.push_out([-40, 3, zl - 0.2], 0.45, prev=[-40, 3, zl + 1.5])
    assert below[2] < zl and above[2] > zl
    # far from everything: nothing (and the bounding boxes skip the work)
    assert a.penetration([0, 60, 2], 0.5) == (0.0, "", None)


def test_shelter_spots_are_clear_of_stalks_and_stems():
    a = default_arena()
    for s in a.shelter_spots():
        assert a.sheltered(s)
        assert fly_depth(a, Fly(p=s.copy())) == 0.0  # the fern spot used to be in the stalk


def test_voluntary_flights_never_enter_a_prop_and_always_land():
    a = default_arena()
    for seed in (1, 4):
        f = Fly(p=a.free_ground([10.0, 10.0, 0.0]), rng=np.random.default_rng(seed))
        t, prev, t0, flights, longest = 0.0, f.mode, 0.0, 0, 0.0
        while t < 90000.0:
            f.step(t, 1.0, a, True, FAR_SPIDER)
            assert fly_depth(a, f) < 0.05, (seed, t, f.p, f.fstate)
            if f.mode == "flight" and prev != "flight":
                flights, t0 = flights + 1, t
            if f.mode != "flight" and prev == "flight":
                longest = max(longest, t - t0)
            prev = f.mode
            t += 1.0
        assert flights >= 3 and longest < 15000.0


def test_voluntary_saccades_are_rapid_30_to_90_degree_turns():
    a = default_arena()
    f = Fly(p=a.free_ground([10.0, 10.0, 0.0]), rng=np.random.default_rng(2))
    seen, t = {}, 0.0
    while t < 90000.0:
        f.step(t, 1.0, a, True, FAR_SPIDER)
        if f.mode == "flight" and f.sac_t0 == t and t > 0.0:
            seen[t] = (abs(math.degrees(f.sac_amp)), f.sac_ms)
        t += 1.0
    amps = np.array([v[0] for v in seen.values()])
    ms = np.array([v[1] for v in seen.values()])
    assert len(seen) >= 10
    assert amps.min() >= SACC_DEG[0] - 1e-6 and amps.max() <= SACC_DEG[1] + 1e-6
    assert ms.min() >= SACC_MS[0] - 1e-6 and ms.max() <= SACC_MS[1] + 1e-6
    assert f.fstats.get("hovers", 0) + f.fstats.get("aborts", 0) + f.fstats.get("retargets", 0) > 0


def run_escape(seed: int, a: Arena):
    """TTMn at t=0 (as the brain would), DLMn 2 ms later, until the fly lands."""
    f = Fly(p=a.free_ground([0.0, 30.0, 0.0]), yaw=0.0, rng=np.random.default_rng(seed))
    sp = Spider(p=f.p + np.array([25.0, 0.0, 0.0]))
    f.ttm(0.0, sp.p, a)
    f.dlm(2.0)
    t, sac, panic_ms = 0.0, [], None
    while t < 20000.0 and (t < 100.0 or f.mode in ("prep", "ballistic", "flight")):
        dt = 0.1 if f.mode in ("prep", "ballistic") else 1.0
        f.step(t, dt, a, True, sp)
        assert fly_depth(a, f) < 0.05, (seed, t, f.p, f.mode, f.fstate)
        if f.mode == "flight" and f.fstate == "panic" and abs(f.sac_t0 - t) < 1e-9:
            sac.append(abs(math.degrees(f.sac_amp)))
        if f.panic_log and panic_ms is None:
            panic_ms = f.panic_log[-1][0]
        t += dt
    return f, sac, panic_ms


def test_escape_is_a_varied_panic_then_a_varied_destination():
    a = default_arena()
    dests, kinds, lengths = set(), set(), []
    for seed in range(10):
        f, jinks, panic_ms = run_escape(seed, a)
        assert f.mode in ("idle", "rest")  # landed
        assert panic_ms is not None and PANIC_MS[0] - 1 <= panic_ms <= PANIC_MS[1] + 2
        assert len(jinks) >= 3 and max(jinks) >= JINK_DEG[0]  # sharp jinks, not a glide
        dests.add(tuple(np.round(f.p, 1)))
        kinds.add(f.panic_log[-1][1])
        lengths.append(panic_ms)
    assert len(dests) >= 4 and len(kinds) >= 2  # not the nearest cover every time
    assert np.std(lengths) > 50.0


def test_bird_will_not_dive_through_a_prop_and_finds_a_clear_corridor():
    a = Arena(rocks=[Rock(20, 0, 10, 10, 30)], mushrooms=[], ferns=[])
    fly = Fly(p=np.array([0.0, 0.0, 0.0]), yaw=0.0)
    fly.set("idle", 0.0)
    b = Bird(rng=np.random.default_rng(0))
    b.p = np.array([60.0, 0.0, 60.0])  # the straight line passes through the tall rock
    assert b._start_dive(0.0, fly, a)
    assert b.dive_wp is not None and b.dive_wp[2] > 30.0  # over the rock, then a stoop
    tucked = Arena(rocks=[Rock(6.0, 0.0, 5.0, 5.0, 30.0)], mushrooms=[], ferns=[])
    assert not b._start_dive(0.0, fly, tucked)  # against a tall rock: no way in, no dive
    b.swoop_now(0.0, fly, a)  # in front of the fly, where the rock is: a clear way in
    assert b.mode == "dive"
    t = 0.0
    while b.mode != "away" and t < 20000.0:
        b.step(t, 0.1 if b.mode == "dive" else 1.0, fly, a, True)
        assert a.penetration(b.p, BIRD_BODY_R)[0] == 0.0, (t, b.mode, b.p)
        t += 0.1 if b.mode == "dive" else 1.0
    assert b.guard == 0


def test_bird_climb_out_turns_its_speed_up_instead_of_sinking():
    a = default_arena()
    fly = Fly(p=a.free_ground([20.0, 20.0, 0.0]))
    fly.set("idle", 0.0)
    b = Bird(rng=np.random.default_rng(1))
    b.swoop_now(0.0, fly, a)
    t, low = 0.0, 1e9
    while b.mode == "dive" and t < 5000.0:
        b.step(t, 0.1, fly, a, True)
        t += 0.1
    b.set("carry", t)  # as when it has caught the fly: fast and low
    while b.mode != "away" and t < 20000.0:
        b.step(t, 1.0, fly, a, True)
        low = min(low, b.p[2])
        assert a.penetration(b.p, BIRD_BODY_R)[0] == 0.0
        t += 1.0
    assert low >= 3.0  # main's climb kept the dive's momentum and sank below the ground


def test_bird_under_a_cap_slides_out_sideways_instead_of_into_it():
    a = Arena(rocks=[], mushrooms=[Mushroom(0, 0, 2.0, 14.0, 30.0, 4.0)], ferns=[], food=[])
    fly = Fly(p=np.array([60.0, 0.0, 0.0]))
    fly.set("idle", 0.0)
    b = Bird(rng=np.random.default_rng(1))
    b.p, b.v, b.yaw = np.array([12.0, 3.0, 6.0]), np.zeros(3), 0.0
    b.set("climb", 0.0)  # a dive that ended under the cap: straight up is blocked
    t = 0.0
    while b.mode != "away" and t < 20000.0:
        b.step(t, 1.0, fly, a, True)
        assert a.penetration(b.p, BIRD_BODY_R)[0] == 0.0
        t += 1.0
    assert b.guard == 0  # main's climb went straight up into the cap and needed push-outs


def test_a_fly_pressed_against_a_rock_takes_off_within_a_second():
    a = Arena(rocks=[Rock(0, 0, 15, 15, 10)], mushrooms=[], ferns=[], food=[])
    f = Fly(p=np.array([-16.0, 0.0, 0.0]), yaw=0.0, rng=np.random.default_rng(1))
    f.goal = np.array([0.0, 0.0, 0.0])  # the rock's centre: no way on foot
    f.set("walk", 0.0)
    t = 0.0
    while f.mode == "walk" and t < 3000.0:
        f.step(t, 1.0, a, True, FAR_SPIDER)
        t += 1.0
    assert f.mode == "flight" and t <= 1000.0
    while t < 6000.0 and f.mode == "flight":
        f.step(t, 1.0, a, True, FAR_SPIDER)
        assert fly_depth(a, f) < 0.05
        t += 1.0
