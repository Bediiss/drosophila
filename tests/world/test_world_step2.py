"""Sandbox Step 2: vigilance, the bird (view and dive blocked by cover), the threat switch,
live silencing and resume-from-rewind (snapshot branching)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from drosophila.world.arena import Arena, Mushroom
from drosophila.world.creatures import BIRD_LOOM_R, BIRD_R, Bird, Fly, Spider, fly_label, seen_theta
from drosophila.world.sim import F, World

EMPTY = Arena(rocks=[], mushrooms=[], ferns=[], food=[])


def test_vigilance_alerts_orients_and_evades_a_growing_threat():
    f = Fly(p=np.zeros(3), yaw=0.0, rng=np.random.default_rng(0))
    f.set("forage", 0.0)
    f.timer = 1e9
    sp = Spider(p=np.array([500.0, 500.0, 0.0]))
    threat_pos = np.array([0.0, 20.0, 0.0])  # to the fly's left
    t, th = 0.0, 12.0
    modes = []
    while t < 4000.0:
        f.threat = {"theta": th, "pos": threat_pos, "kind": "spider"}
        f.step(t, 5.0, EMPTY, True, sp)
        modes.append(f.mode)
        th += 0.02  # slowly growing: a lingering stalk
        t += 5.0
    assert "alert" in modes
    assert fly_label("alert", False, False, False).startswith("Alert")
    assert modes[-1] in ("evade", "flight", "idle")  # backed off (on foot or a short flit)
    assert f.escape is False  # vigilance never fires the escape


def test_alert_fly_turns_to_face_the_threat_and_can_still_gf_escape():
    f = Fly(p=np.zeros(3), yaw=0.0, rng=np.random.default_rng(0))
    f.set("idle", 0.0)
    sp = Spider(p=np.array([500.0, 500.0, 0.0]))
    for k in range(200):
        f.threat = {"theta": 12.0, "pos": np.array([0.0, 20.0, 0.0]), "kind": "spider"}
        f.step(k * 5.0, 5.0, EMPTY, True, sp)
    assert f.mode == "alert"
    assert abs(math.remainder(f.yaw - math.pi / 2, 2 * math.pi)) < 0.2  # facing it
    f.ttm(1000.0, np.array([0.0, 20.0]))  # the real brain fires during the alert
    assert f.mode == "prep" and f.escape


def test_bird_cannot_see_or_dive_into_cover():
    a = Arena(rocks=[], mushrooms=[Mushroom(0, 0, 2.0, 9.0, 13, 3.5)], ferns=[], food=[])
    hidden = Fly(p=np.array([4.0, 0.0, 0.0]))
    b = Bird(p=np.array([0.0, 0.0, 150.0]), mode="circle")
    assert not b.sees(hidden, a)
    exposed = Fly(p=np.array([40.0, 0.0, 0.0]))
    assert b.sees(exposed, a)
    b.swoop_now(0.0, exposed)
    assert b.mode == "dive"
    exposed.p = np.array([4.0, 0.0, 0.0])  # the fly darts under the cap mid-dive
    t = 0.0
    while b.mode == "dive" and t < 3000:
        b.step(t, 1.0, exposed, a, True)
        t += 1.0
    assert b.mode == "climb"
    assert b.p[2] > 3.0


def test_swoop_starts_in_the_fly_s_field_of_view():
    f = Fly(p=np.zeros(3), yaw=1.0)
    b = Bird(rng=np.random.default_rng(2))
    b.swoop_now(0.0, f)
    th, why = seen_theta(f.eye, f.yaw, b.p, BIRD_R, EMPTY)
    assert why == "visible" and th > 3.0
    assert b.dive_speed == pytest.approx(BIRD_LOOM_R / b.dive_rv_ms)  # r/v of the silhouette


class StubBrain:
    n, dt = 32, 0.1

    def __init__(self):
        self.gf = np.array([0, 1])
        self.cells = {"GF": [0, 1], "TTMn": [2, 3], "PSI": [4, 5], "DLMn": [6, 7]}
        self.lc4, self.lplc2 = [8, 9], [10, 11]
        self.step = 0
        self.thetas = []
        self.silenced = ()

    def tick(self, th):
        th = np.asarray(th, float)
        self.thetas.extend(th.tolist())
        self.step += len(th)
        z = np.zeros((len(th), 2))
        return SimpleNamespace(spikes=np.zeros((0, 2), np.int64), v_gf=z, rates=z)

    def snapshot(self):
        return {"step": self.step}

    def restore(self, s):
        self.step = s["step"]

    def reseed(self, seed):
        pass

    def set_silenced(self, names):
        self.silenced = tuple(names)


def test_switching_predators_is_fed_as_a_fresh_appearance():
    w = World(StubBrain(), arena=EMPTY)
    w.fly.p, w.fly.yaw = np.zeros(3), 0.0
    w.fly.set("rest", 0.0)
    w.fly.timer = 1e12
    w.spider.p = np.array([22.0, 0.0, 0.0])
    w.spider.set("recover", 0.0)  # holds still
    w.bird.swoop_now(0.0, w.fly)
    for _ in range(20000):  # until the dive is over
        w.step(w.tick_size())
        if w.bird.mode != "dive":
            break
    th = np.array(w.brain.thetas)
    gaps = [k for k in range(1, len(th) - 1) if th[k] == 0.0 and th[k - 1] > 5 and th[k + 1] > 5]
    assert gaps, "a spider -> bird switch must pass through one zero sample (no fake expansion)"


def test_resume_truncates_the_future_and_continues():
    w = World(StubBrain(), arena=EMPTY)
    while w.t < 1500:
        w.step(w.tick_size())
    n_before = w.dvr.count
    reached = w.resume_from(733.0)
    assert 733.0 <= reached <= 738.0 + 1e-6
    assert w.dvr.count == int(round(reached))  # frames after the resume point are gone
    assert all(s[0] <= reached for s in w.snaps)
    while w.t < 1500:
        w.step(w.tick_size())
    rows = w.dvr.window(w.t, 2000)
    assert np.allclose(np.diff(rows[:, F["t"]]), 1.0) and w.dvr.count == n_before


def test_resume_in_a_wrapped_buffer_keeps_a_consistent_span():
    """Regression: once the ring has wrapped, the dropped future had overwritten the oldest
    frames; they must leave the buffer (the span used to come out inverted)."""
    from drosophila.world.sim import DVR

    w = World(StubBrain(), arena=EMPTY)
    w.dvr = DVR(StubBrain.n, seconds=0.5)  # 500 frames: wraps quickly
    while w.t < 1500:
        w.step(w.tick_size())
    w.resume_from(1150.0)
    t0, t1 = w.dvr.span
    assert t0 <= t1
    rows = w.dvr.window(t1, 1000)
    assert np.allclose(np.diff(rows[:, F["t"]]), 1.0)
    with pytest.raises(ValueError):
        w.resume_from(600.0)  # overwritten: no longer in the buffer
    while w.t < 1800:
        w.step(w.tick_size())
    t0, t1 = w.dvr.span
    assert t1 - t0 == pytest.approx(499.0)


# ---- real brain (local data) -----------------------------------------------------------------
def _brain():
    pytest.importorskip("numba")
    from drosophila.connectome.cache import REPO_ROOT

    if not (REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet").exists():
        pytest.skip("needs the local escape subgraph (data/)")
    from drosophila.experiments.baseline import load_baseline
    from drosophila.world.brain_rt import RealtimeBrain

    return load_baseline, RealtimeBrain


def test_live_silencing_gf_blocks_the_jump_and_lc4_weakens_the_drive():
    from drosophila.sim.stimulus import Loom

    load_baseline, RealtimeBrain = _brain()
    b = load_baseline()
    th = Loom(rv_ms=14.0, onset_ms=100.0).theta(np.arange(0, 400, 0.1))
    rb = RealtimeBrain(b, seed=0)
    ttmn = set(rb.cells["TTMn"])
    seed = None
    for s in range(60):  # a seed whose loom makes the fly jump
        rb.reset(s)
        if np.isin(rb.tick(th).spikes[:, 0], list(ttmn)).any():
            seed = s
            break
    assert seed is not None
    rb.set_silenced(["GF"])
    rb.reset(seed)
    assert not np.isin(rb.tick(th).spikes[:, 0], list(ttmn)).any()  # no jump command
    rb.set_silenced([])
    rb.reset(seed)
    assert np.isin(rb.tick(th).spikes[:, 0], list(ttmn)).any()  # switch off: back as before
    quiet = RealtimeBrain(b, seed=0, gf_noise=False)
    quiet.reset(1)
    peak = quiet.tick(th).v_gf.max()
    quiet.set_silenced(["LC4"])
    quiet.reset(1)
    assert quiet.tick(th).v_gf.max() < peak - 0.5  # LC4 off: much less drive


def test_resume_from_rewind_replays_exactly_and_branches():
    load_baseline, RealtimeBrain = _brain()
    b = load_baseline()
    w = World(RealtimeBrain(b, seed=0), seed=11)
    while w.t < 1000:
        w.step(w.tick_size())
    w.attack_now()
    while w.t < 2500:
        w.step(w.tick_size())
    ref = w.dvr.window(2500, 2500).copy()
    w.resume_from(1734.0)
    while w.t < 2500:
        w.step(w.tick_size())
    assert np.array_equal(ref, w.dvr.window(2500, 2500))  # nothing changed: identical
    w.resume_from(1734.0)
    w.brain.set_silenced(["GF"])  # the counterfactual: same moment, GF switched off
    while w.t < 2500:
        w.step(w.tick_size())
    rows = w.dvr.window(2500, 2500)
    assert np.allclose(np.diff(rows[:, F["t"]]), 1.0)
