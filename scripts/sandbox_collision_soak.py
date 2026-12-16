"""Gate 2.5: headless collision / stuck / motion soak of the sandbox (default sliders, real brain).

Every world step it checks, against the analytic prop colliders in arena.py:
  fly penetration   the fly's body sphere (centre FLY_R above its feet) overlaps a rock, stem,
                    cap, fern stalk or fern blade by more than TOL mm (not while caught)
  bird penetration  the bird's body sphere overlaps a prop by more than TOL mm (while present);
                    (bird_guard_pushes: the climb-out's last-resort push-outs, 0 = never needed)
  stuck episode     the fly means to move (walk, evade, flight other than a hover pause) but its
                    position stays within 1 mm for more than 1.5 s
It also reports the motion the controllers produced: yaw saccades in flight (yaw rate above
500 deg/s, merged), escape launch scatter around the away direction, panic-burst lengths,
escape destinations, landing aborts and mid-flight retargets.

Usage: uv run --group world python scripts/sandbox_collision_soak.py [--minutes 5] [--seeds 0]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter

import numpy as np

TOL = 0.05  # mm of overlap tolerated (float noise at contact)
FLY_R = 0.45  # fly body sphere radius (mm), centre this far above the feet
BIRD_BODY_R = 5.0  # bird body sphere radius (mm): the stooping body with folded wings
STUCK_MM, STUCK_MS = 1.0, 1500.0


def soak(b, seed: int, minutes: float) -> dict:
    from drosophila.world.brain_rt import RealtimeBrain
    from drosophila.world.creatures import wrap
    from drosophila.world.sim import World

    w = World(RealtimeBrain(b, seed=seed), seed=seed)
    a = w.arena
    end = minutes * 60_000.0
    pen = {"fly": Counter(), "bird": Counter()}  # episodes by kind
    pen_steps = {"fly": 0, "bird": 0}
    max_depth = {"fly": 0.0, "bird": 0.0}
    inside = {"fly": False, "bird": False}
    stuck_eps, anchor, anchor_t, stuck_open, longest_stall = 0, None, 0.0, False, 0.0
    sacc, cur = [], None  # saccades: (amplitude deg, duration ms); cur = [t0, t1, yaw0, yaw1]
    prev_yaw, prev_t, prev_mode = w.fly.yaw, 0.0, w.fly.mode
    launches, panic_ms, dests = [], [], Counter()
    flights = Counter()
    t_wall = time.perf_counter()
    steps = 0
    while w.t < end:
        dt = w.tick_size()
        w.step(dt)
        steps += 1
        f, bd = w.fly, w.bird
        # ---- penetrations
        checks = []
        if f.mode != "caught":
            checks.append(("fly", f.p + np.array([0.0, 0.0, FLY_R]), FLY_R))
        if bd.mode != "away":
            checks.append(("bird", bd.p, BIRD_BODY_R))
        for who in ("fly", "bird"):
            hit = next((c for c in checks if c[0] == who), None)
            dep, kind = (a.penetration(hit[1], hit[2])[:2]) if hit else (0.0, "")
            if dep > TOL:
                pen_steps[who] += 1
                max_depth[who] = max(max_depth[who], dep)
                if not inside[who]:
                    pen[who][kind] += 1
                inside[who] = True
            else:
                inside[who] = False
        # ---- stuck (meaning to move, not moving)
        moving = f.mode in ("walk", "evade") or (
            f.mode == "flight" and getattr(f, "fstate", "") != "hover"
        )
        if not moving:
            anchor, stuck_open = None, False
        elif anchor is None or np.linalg.norm(f.p - anchor) > STUCK_MM:
            anchor, anchor_t, stuck_open = f.p.copy(), w.t, False
        else:
            longest_stall = max(longest_stall, w.t - anchor_t)
            if w.t - anchor_t > STUCK_MS and not stuck_open:
                stuck_eps += 1
                stuck_open = True
        # ---- flight motion: yaw saccades
        if f.mode == "flight" and prev_mode == "flight":
            rate = abs(wrap(f.yaw - prev_yaw)) / max(w.t - prev_t, 1e-9)  # rad/ms
            if math.degrees(rate) * 1000.0 > 500.0:
                if cur is not None and prev_t - cur[1] <= 2.0:
                    cur[1], cur[3] = w.t, cur[3] + wrap(f.yaw - prev_yaw)
                else:
                    if cur is not None:
                        sacc.append(cur)
                    cur = [prev_t, w.t, 0.0, wrap(f.yaw - prev_yaw)]
        if f.mode == "flight" and prev_mode != "flight":
            flights["escape" if f.escape else ("evade" if f.evading else "voluntary")] += 1
        if f.mode == "prep" and prev_mode != "prep":
            thr = w._threat_xy()
            if thr is not None:
                away = math.atan2(f.p[1] - thr[1], f.p[0] - thr[0])
                launches.append(
                    (
                        math.degrees(wrap(f.escape_dir - away)),
                        math.degrees(getattr(f, "escape_elev", math.radians(65.0))),
                    )
                )
        ps = getattr(f, "panic_log", None)
        if ps:
            for ms, kind in ps:
                panic_ms.append(ms)
                dests[kind] += 1
            ps.clear()
        prev_yaw, prev_t, prev_mode = f.yaw, w.t, f.mode
    if cur is not None:
        sacc.append(cur)
    amp = np.array([abs(math.degrees(s[3])) for s in sacc]) if sacc else np.zeros(0)
    dur = np.array([s[1] - s[0] for s in sacc]) if sacc else np.zeros(0)
    big = amp >= 30.0

    def pct(x, q):
        return float(np.percentile(x, q)) if len(x) else None

    az = np.array([la[0] for la in launches])
    el = np.array([la[1] for la in launches])
    fs = getattr(w.fly, "fstats", {})
    return {
        "seed": seed,
        "sim_minutes": minutes,
        "wall_s": time.perf_counter() - t_wall,
        "steps": steps,
        "fly_penetrations": {"episodes": dict(pen["fly"]), "steps": pen_steps["fly"]},
        "fly_max_depth_mm": max_depth["fly"],
        "bird_penetrations": {"episodes": dict(pen["bird"]), "steps": pen_steps["bird"]},
        "bird_max_depth_mm": max_depth["bird"],
        "bird_guard_pushes": w.bird.guard,  # last-resort push-outs (the planner missed a prop)
        "stuck_episodes": stuck_eps,
        "longest_stall_ms": longest_stall,
        "flights": dict(flights),
        "saccades": {
            "n_ge30deg": int(big.sum()),
            "amp_deg_p10_p50_p90": [pct(amp[big], 10), pct(amp[big], 50), pct(amp[big], 90)],
            "dur_ms_p10_p50_p90": [pct(dur[big], 10), pct(dur[big], 50), pct(dur[big], 90)],
        },
        "escape_launch": {
            "n": len(launches),
            "azimuth_dev_deg_mean_sd": [float(az.mean()), float(az.std())] if len(az) else None,
            "elevation_deg_min_max": [float(el.min()), float(el.max())] if len(el) else None,
        },
        "panic_ms_min_med_max": [
            float(min(panic_ms)) if panic_ms else None,
            float(np.median(panic_ms)) if panic_ms else None,
            float(max(panic_ms)) if panic_ms else None,
        ],
        "escape_destinations": dict(dests),
        "flight_stats": dict(fs),
        "world_stats": dict(w.stats),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    from drosophila.experiments.baseline import load_baseline

    b = load_baseline()
    res = []
    for s in a.seeds:
        r = soak(b, s, a.minutes)
        res.append(r)
        print(json.dumps(r, default=float), flush=True)
    from drosophila.world.telemetry import Telemetry

    print("saved", Telemetry.save("collision_soak", {"runs": res}))


if __name__ == "__main__":
    main()
