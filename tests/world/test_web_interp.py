"""Runs the browser-side tests (tests/web/*.test.mjs) under Node, if present."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node") is None
CREATURES = ("fly", "spider", "bird")
sys.path.insert(0, str(Path(__file__).parent))


def _node(*args):
    r = subprocess.run(["node", *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.mark.skipif(NODE, reason="node not installed")
def test_interp_js():
    _node(ROOT / "tests/web/interp.test.mjs")


@pytest.mark.skipif(NODE, reason="node not installed")
def test_cascade_js():
    _node(ROOT / "tests/web/cascade.test.mjs")


def _catch_and_respawn(kind: str) -> list[dict]:
    """60 Hz live frames (world time) from a strike until 0.5 s after the fly respawns."""
    from test_world_sim import StubBrain

    from drosophila.world.sim import World

    w = World(StubBrain(), seed=0)
    frames, caught, respawn_t, next_frame, next_strike = [], False, None, 0.0, 0.0
    while w.t < 20_000.0:
        if not caught and w.t >= next_strike:
            (w.swoop_now if kind == "bird" else w.attack_now)()
            next_strike = w.t + 3000.0
        w.step(w.tick_size())
        if w.fly.mode == "caught" and not caught:
            if w.fly.caught_by != kind:
                continue
            caught = True
        if w.t >= next_frame:
            next_frame += 1000.0 / 60.0
            st = w.live_state()
            frames.append({"t": st["t"], "mode": "live", **{k: st[k] for k in CREATURES}})
        if caught and w.fly.mode != "caught" and respawn_t is None:
            respawn_t = w.t
        if respawn_t is not None and w.t > respawn_t + 500.0:
            break
    assert caught and respawn_t is not None, f"no {kind} catch and respawn"
    return frames[-240:]  # the last 4 s: the catch, the carry or the feed, the respawn


@pytest.mark.skipif(NODE, reason="node not installed")
def test_respawn_never_shows_the_fly_or_camera_in_the_void(tmp_path):
    runs = {kind: _catch_and_respawn(kind) for kind in ("bird", "spider")}
    # the bug this guards: carried off by the bird, the fly is parked high above the arena
    assert max(f["fly"]["p"][2] for f in runs["bird"]) > 300.0
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(runs, default=lambda o: o.tolist()))
    out = _node(ROOT / "tests/web/respawn.test.mjs", path)
    assert "respawn tests passed" in out
    print(out)
