"""Gate 0: headless gameplay pacing audit of the sandbox (default sliders, real brain).

Encounter = a spider strike (enters "crouch") or a bird dive (enters "dive"). Its outcome:
  caught       the fly was caught before the predator gave up
  gf_escape    the brain's GF -> TTMn launch happened during it and the fly was not caught
  evaded       non-GF vigilance (evade / evading flit) and not caught
  miss         none of the above (lunge/dive missed a fly that did nothing)
Interesting events = encounter starts, GF spikes, catches, vigilance alerts.

Usage: uv run --group world python scripts/sandbox_pacing_audit.py [--minutes 3] [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import numpy as np


def audit(b, seed: int, minutes: float) -> dict:
    from drosophila.world.brain_rt import RealtimeBrain
    from drosophila.world.sim import World

    w = World(RealtimeBrain(b, seed=seed), seed=seed)
    end = minutes * 60_000.0
    enc = []  # dicts: kind, t0, outcome
    open_enc = {}
    prev = {"spider": w.spider.mode, "bird": w.bird.mode, "fly": w.fly.mode}
    gf0 = 0
    events = []  # (t, kind)
    tfrac = Counter()
    while w.t < end:
        dt = w.tick_size()
        t_before = w.t
        w.step(dt)
        f, s, bd = w.fly, w.spider, w.bird
        # time budget
        hidden = w.arena.sheltered(f.p)
        if f.mode == "caught":
            cat = "caught"
        elif f.mode in ("prep", "ballistic") or (f.mode == "flight" and f.escape):
            cat = "gf_escape"
        elif f.mode == "rest" and hidden:
            cat = "hiding"
        elif f.mode in ("rest", "idle"):
            cat = "idle"
        else:
            cat = "active"  # walk, forage, voluntary flight, alert, evade
        tfrac[cat] += w.t - t_before
        # encounters
        for kind, mode, start in (("spider", s.mode, "crouch"), ("bird", bd.mode, "dive")):
            if mode == start and prev[kind] != start:
                open_enc[kind] = {
                    "kind": kind,
                    "t0": w.t,
                    "gf": False,
                    "evade": False,
                    "caught": False,
                }
                events.append((w.t, f"{kind}_attack"))
            e = open_enc.get(kind)
            if e is not None:
                if f.mode == "prep" and f.escape:
                    e["gf"] = True
                if f.mode == "evade" or (f.mode == "flight" and f.evading):
                    e["evade"] = True
                if f.mode == "caught" and f.caught_by == kind:
                    e["caught"] = True
                over = (kind == "spider" and mode in ("recover", "feed", "patrol", "search")) or (
                    kind == "bird" and mode in ("climb", "carry", "away")
                )
                if over:
                    e["outcome"] = (
                        "caught"
                        if e["caught"]
                        else "gf_escape"
                        if e["gf"]
                        else "evaded"
                        if e["evade"]
                        else "miss"
                    )
                    e["t1"] = w.t
                    enc.append(e)
                    open_enc.pop(kind)
        if f.mode == "alert" and prev["fly"] != "alert":
            events.append((w.t, "alert"))
        if f.mode == "caught" and prev["fly"] != "caught":
            events.append((w.t, "caught"))
        if w.stats["gf_spikes"] > gf0:
            events.append((w.t, "gf_spike"))
            gf0 = w.stats["gf_spikes"]
        prev = {"spider": s.mode, "bird": bd.mode, "fly": f.mode}
    total = sum(tfrac.values())
    ev_t = sorted(t for t, _ in events)
    gaps = np.diff([0.0, *ev_t, end]) / 1000.0
    att_t = sorted(e["t0"] for e in enc)
    att_gaps = np.diff([0.0, *att_t, end]) / 1000.0
    out = {
        "seed": seed,
        "sim_minutes": minutes,
        "encounters": len(enc),
        "by_kind": {
            k: dict(Counter(e["outcome"] for e in enc if e["kind"] == k))
            for k in ("spider", "bird")
        },
        "gf_spikes": w.stats["gf_spikes"],
        "catches": w.stats["caught"],
        "escape_rate": {
            k: (
                sum(e["outcome"] == "gf_escape" for e in enc if e["kind"] == k)
                / max(1, sum(e["kind"] == k for e in enc))
            )
            for k in ("spider", "bird")
        },
        "event_counts": dict(Counter(k for _, k in events)),
        "dead_time_s": {
            "mean": float(gaps.mean()),
            "median": float(np.median(gaps)),
            "max": float(gaps.max()),
        },
        "time_between_attacks_s": {"mean": float(att_gaps.mean()), "max": float(att_gaps.max())},
        "time_share": {k: v / total for k, v in tfrac.items()},
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    from drosophila.experiments.baseline import load_baseline

    b = load_baseline()
    res = []
    for s in a.seeds:
        t0 = time.perf_counter()
        r = audit(b, s, a.minutes)
        r["wall_s"] = time.perf_counter() - t0
        res.append(r)
        print(json.dumps(r, default=float), flush=True)
    from drosophila.world.telemetry import Telemetry

    print("saved", Telemetry.save("pacing_audit", {"runs": res}))


if __name__ == "__main__":
    main()
