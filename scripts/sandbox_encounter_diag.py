"""Gate 1b: per-encounter diagnostic of why the fly rarely escapes (no behaviour change).

For every natural encounter (spider strike = enters "crouch", bird = enters "dive") at default
sliders, record from the real brain:
  gf_peak_mv     highest GF voltage (either side, every 0.1 ms step) during the encounter;
                 read after each step's spike reset, so a step where the GF fires reads < 4 mV
  gf_fired       GF spike times in the encounter, and gf_lead_ms = contact - first GF spike
  visible_ms     how long the attacker was on the eye (encoder theta > 0) before contact / end
  first_view     why it was not visible at strike start: visible / blind / occluded / away
  theta_max      largest angular size it reached on the eye (deg)
  strike_ms      strike start (lunge / dive) to contact
and compare visible_ms with the encoder delays read from the brain (LC4 k_v, LPLC2 k_s steps).

usage: uv run --group world python scripts/sandbox_encounter_diag.py [--minutes 3] [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np


def run(b, seed: int, minutes: float) -> tuple[list[dict], dict]:
    from drosophila.world.brain_rt import RealtimeBrain
    from drosophila.world.sim import World

    brain = RealtimeBrain(b, seed=seed)
    w = World(brain, seed=seed)
    peak = [-1e9]
    orig = brain.tick

    def tick(th):  # observe only: same call, same result
        r = orig(th)
        peak[0] = max(peak[0], float(np.max(r.v_gf)))
        return r

    brain.tick = tick
    delays = {"lc4_ms": brain.k_v * brain.dt, "lplc2_ms": brain.k_s * brain.dt}
    open_ = {}
    out = []
    prev = {"spider": w.spider.mode, "bird": w.bird.mode}
    n_gf = 0
    end = minutes * 60_000.0
    while w.t < end:
        w.step(w.tick_size())
        f = w.fly
        for kind, mode, start, strike in (
            ("spider", w.spider.mode, "crouch", "lunge"),
            ("bird", w.bird.mode, "dive", "dive"),
        ):
            if mode == start and prev[kind] != start:
                peak[0] = -1e9
                views = w._views(w.fly.eye, w.fly.yaw)  # this predator's own visibility now
                open_[kind] = {
                    "kind": kind,
                    "seed": seed,
                    "t0": w.t,
                    "first_view": views[0 if kind == "spider" else 1][1],
                    "t_strike": None,
                    "t_seen": None,
                    "theta_max": 0.0,
                    "gf": False,
                    "caught": False,
                    "gf_t": [],
                }  # fmt: skip
            e = open_.get(kind)
            if e is None:
                continue
            e["gf_peak_mv"] = max(e.get("gf_peak_mv", -1e9), peak[0])
            if w.stats["gf_spikes"] > n_gf:
                e["gf_t"].append(w.t)
            peak[0] = -1e9
            if mode == strike and e["t_strike"] is None:
                e["t_strike"] = w.t
            if w.threat == kind and w.theta > 0:
                if e["t_seen"] is None:
                    e["t_seen"] = w.t
                e["theta_max"] = max(e["theta_max"], w.theta)
            if f.mode == "prep" and f.escape:
                e["gf"] = True
            if f.mode == "caught" and f.caught_by == kind and not e["caught"]:
                e["caught"], e["t_contact"] = True, w.t
            over = (kind == "spider" and mode in ("recover", "feed", "patrol", "search")) or (
                kind == "bird" and mode in ("climb", "carry", "away")
            )
            if over:
                t_end = e.get("t_contact", w.t)
                e["visible_ms"] = (t_end - e["t_seen"]) if e["t_seen"] is not None else 0.0
                e["strike_ms"] = (t_end - e["t_strike"]) if e["t_strike"] is not None else None
                e["outcome"] = "caught" if e["caught"] else ("gf_escape" if e["gf"] else "other")
                e["gf_lead_ms"] = (t_end - e["gf_t"][0]) if e["gf_t"] else None
                out.append(e)
                open_.pop(kind)
        prev = {"spider": w.spider.mode, "bird": w.bird.mode}
        n_gf = w.stats["gf_spikes"]
    return out, delays


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    from drosophila.experiments.baseline import load_baseline
    from drosophila.world.telemetry import Telemetry

    b = load_baseline()
    enc, delays = [], {}
    for s in a.seeds:
        e, delays = run(b, s, a.minutes)
        enc += e
    print("encoder delays (from the brain):", delays)
    print(f"{'kind':6s} {'outcome':9s} {'first view':10s} {'GF peak mV':>10s} {'theta max':>9s} "
          f"{'visible ms':>10s} {'strike ms':>9s} {'GF lead ms':>10s}")  # fmt: skip
    for e in sorted(enc, key=lambda e: (e["kind"], e["outcome"])):
        sm = f"{e['strike_ms']:9.1f}" if e["strike_ms"] is not None else f"{'-':>9s}"
        sm += f" {e['gf_lead_ms']:10.1f}" if e["gf_lead_ms"] is not None else f" {'-':>10s}"
        print(f"{e['kind']:6s} {e['outcome']:9s} {e['first_view']:10s} {e['gf_peak_mv']:10.2f} "
              f"{e['theta_max']:9.1f} {e['visible_ms']:10.1f} {sm}")  # fmt: skip
    summary = {}
    for kind in ("spider", "bird"):
        es = [e for e in enc if e["kind"] == kind]
        if not es:
            continue
        pk = np.array([e["gf_peak_mv"] for e in es])
        vis = np.array([e["visible_ms"] for e in es])
        summary[kind] = {
            "n": len(es),
            "outcomes": dict(Counter(e["outcome"] for e in es)),
            "first_view": dict(Counter(e["first_view"] for e in es)),
            "gf_peak_mv_p50_max": [float(np.median(pk)), float(pk.max())],
            "gf_fired": sum(bool(e["gf_t"]) for e in es),
            "gf_fired_but_caught": sum(bool(e["gf_t"]) and e["caught"] for e in es),
            "peak_3_to_4mV_no_spike": int(
                sum((e["gf_peak_mv"] >= 3.0) and not e["gf_t"] for e in es)
            ),
            "never_visible": int((vis <= 0).sum()),
            "visible_shorter_than_lplc2_delay": int(((vis > 0) & (vis < delays["lplc2_ms"])).sum()),
            "visible_ms_p50": float(np.median(vis)),
        }
    print(json.dumps(summary, indent=1))
    print(
        "saved",
        Telemetry.save("encounter_diag", {"delays": delays, "summary": summary, "encounters": enc}),
    )


if __name__ == "__main__":
    main()
