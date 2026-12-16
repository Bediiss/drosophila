"""Gate 2 step 1: how the predators loom on the fly's eye, against what the frozen circuit fires to.

Measurement only (no behaviour change). Two parts:

A. World encounters (same seeds / minutes / encounter definition as sandbox_encounter_diag.py).
   Every 1 ms of an encounter: theta (deg, what the encoder gets), the predator's distance from
   the eye, the GF voltage. Per encounter: theta at strike start, dtheta/dt peak (deg/ms), time
   with dtheta/dt above the LC4 encoder's midpoint (0.48 deg/ms), the approach speed during the
   strike as r/v (ms, the predator's sphere radius over its closing speed), the strike duration,
   theta at contact, the GF peak and when it came relative to contact.

B. Reference: the same frozen RealtimeBrain fed an ideal head-on loom of a sphere at constant
   speed (r/v), from 5 deg until contact at theta_contact, then nothing (contact = caught, so a
   later spike is too late). P(GF spike before contact) per r/v: the ceiling the world can reach
   with that loom.

usage: uv run --group world python scripts/sandbox_approach_curves.py [--minutes 3] [--seeds 0 1 2]
       [--ref-trials 60]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

LC4_MID = 0.48  # deg/ms, midpoint of the encoder's velocity sigmoid (brain_rt._vel_exc)


def world_curves(b, seed: int, minutes: float) -> list[dict]:
    from drosophila.world.brain_rt import RealtimeBrain
    from drosophila.world.creatures import BIRD_R, SPIDER_R
    from drosophila.world.sim import World

    brain = RealtimeBrain(b, seed=seed)
    w = World(brain, seed=seed)
    vmax = [-1e9]
    orig = brain.tick

    def tick(th):  # observe only
        r = orig(th)
        vmax[0] = max(vmax[0], float(np.max(r.v_gf)))
        return r

    brain.tick = tick
    prev = {"spider": w.spider.mode, "bird": w.bird.mode}
    open_, out = {}, []
    n_gf = 0
    end = minutes * 60_000.0
    while w.t < end:
        w.step(w.tick_size())
        f = w.fly
        for kind, mode, start, strike, rad in (
            ("spider", w.spider.mode, "crouch", "lunge", SPIDER_R),
            ("bird", w.bird.mode, "dive", "dive", BIRD_R),
        ):
            if mode == start and prev[kind] != start:
                open_[kind] = {
                    "kind": kind,
                    "seed": seed,
                    "t0": w.t,
                    "r": rad,
                    "rows": [],
                    "t_strike": None,
                    "gf_t": [],
                    "caught": False,
                    "gf": False,
                }
            e = open_.get(kind)
            if e is None:
                continue
            if mode == strike and e["t_strike"] is None:
                e["t_strike"] = w.t
            c = w.spider.centre if kind == "spider" else w.bird.p
            dist = float(np.linalg.norm(c - f.eye))
            th = w.theta if w.threat == kind else 0.0
            e["rows"].append((w.t, th, dist, vmax[0]))
            vmax[0] = -1e9
            if w.stats["gf_spikes"] > n_gf:
                e["gf_t"].append(w.t)
            if f.mode == "prep" and f.escape:
                e["gf"] = True
            if f.mode == "caught" and f.caught_by == kind and not e["caught"]:
                e["caught"], e["t_contact"] = True, w.t
            over = (kind == "spider" and mode in ("recover", "feed", "patrol", "search")) or (
                kind == "bird" and mode in ("climb", "carry", "away")
            )
            if over:
                out.append(summarise(e))
                open_.pop(kind)
        prev = {"spider": w.spider.mode, "bird": w.bird.mode}
        n_gf = w.stats["gf_spikes"]
    return out


def summarise(e: dict) -> dict:
    a = np.array(e["rows"])  # t, theta, dist, vgf
    t, th, dist, vgf = a.T
    # resample to 1 ms for the derivatives
    tg = np.arange(t[0], t[-1] + 1e-9, 1.0)
    thg, dg = np.interp(tg, t, th), np.interp(tg, t, dist)
    thd = np.diff(thg, prepend=thg[0])  # deg/ms
    thd[np.r_[True, thg[:-1] <= 0]] = 0.0  # appearance is not expansion
    t_end = e.get("t_contact", t[-1])
    s = e["t_strike"]
    strike = (tg >= s) & (tg <= t_end) if s is not None else np.zeros_like(tg, bool)
    closing = -np.diff(dg, prepend=dg[0])  # mm/ms
    v_strike = float(np.median(closing[strike][1:])) if strike.sum() > 2 else float("nan")
    ip = int(np.argmax(vgf))
    out = {
        "kind": e["kind"],
        "seed": e["seed"],
        "outcome": "caught" if e["caught"] else ("gf_escape" if e["gf"] else "other"),
        "gf_fired": bool(e["gf_t"]),
        "strike_ms": (t_end - s) if s is not None else None,
        "theta_at_strike": float(np.interp(s, t, th)) if s is not None else None,
        "dist_at_strike": float(np.interp(s, t, dist)) if s is not None else None,
        "theta_end": float(th[-1] if not e["caught"] else np.interp(t_end, t, th)),
        "theta_max": float(th.max()),
        "thd_max": float(thd.max()),
        "ms_above_lc4_mid": float((thd > LC4_MID).sum()),
        "rv_strike_ms": e["r"] / v_strike if v_strike and v_strike > 0 else None,
        "gf_peak_mv": float(vgf.max()),
        "gf_peak_before_end_ms": float(t_end - t[ip]),
        "visible_ms": float(((thg > 0) & (tg <= t_end)).sum()),
    }
    # the curve itself (1 ms; last 600 ms before the end) for plots / the PR
    keep = tg >= t_end - 600
    out["curve"] = {
        "t_rel_ms": (tg[keep] - t_end).round(1).tolist(),
        "theta": thg[keep].round(3).tolist(),
        "dist": dg[keep].round(3).tolist(),
        "vgf_max_ms": _per_ms_max(t, vgf, tg)[keep].round(3).tolist(),
    }
    return out


def _per_ms_max(t, v, tg) -> np.ndarray:
    """Highest GF voltage in each 1 ms bin of the grid (steps are 0.1-5 ms)."""
    out = np.full(len(tg), -np.inf)
    idx = np.clip(np.searchsorted(tg, t, side="left"), 0, len(tg) - 1)
    np.maximum.at(out, idx, v)
    return _ffill(out)


def _ffill(a: np.ndarray) -> np.ndarray:
    m = np.isfinite(a)
    idx = np.where(m, np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    return np.where(m.any(), a[idx], 0.0)


def reference(b, rvs, theta_contact: float, trials: int, seed0: int = 1000) -> dict:
    """Ideal head-on looms through the frozen brain: P(GF spike before contact)."""
    from drosophila.world.brain_rt import RealtimeBrain

    brain = RealtimeBrain(b, seed=seed0)
    dt = brain.dt
    pre = int(400 / dt)  # 400 ms of nothing first (GF noise settles, as the M2 convention)
    out = {}
    for rv in rvs:
        # theta(t) = 2 atan(r/d), d = v (tc - t): t_to_contact for theta0 = 5 deg
        tt0 = rv / math.tan(math.radians(5.0) / 2)
        ttc = rv / math.tan(math.radians(theta_contact) / 2)
        tau = np.arange(tt0, ttc, -dt)  # time to collision (ms)
        theta = np.degrees(2 * np.arctan(rv / tau))
        drive = np.concatenate([np.zeros(pre), theta])
        hits, leads = 0, []
        for k in range(trials):
            brain.reset(seed0 + k)
            r = brain.tick(drive)
            gfs = [s for n, s in r.spikes if n in set(brain.gf.tolist()) and s >= pre]
            if gfs:
                hits += 1
                leads.append((len(drive) - gfs[0]) * dt)
        out[rv] = {
            "p_gf_before_contact": hits / trials,
            "lead_ms_p50": float(np.median(leads)) if leads else None,
            "loom_ms_from_5deg": float(len(theta) * dt),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ref-trials", type=int, default=60)
    a = ap.parse_args()
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    from drosophila.experiments.baseline import load_baseline
    from drosophila.world.telemetry import Telemetry

    b = load_baseline()
    enc = []
    for s in a.seeds:
        enc += world_curves(b, s, a.minutes)
    cols = ("kind", "outcome", "strike_ms", "rv_strike_ms", "theta_at_strike", "theta_end",
            "thd_max", "ms_above_lc4_mid", "gf_peak_mv", "gf_peak_before_end_ms")  # fmt: skip
    print(" ".join(f"{c[:12]:>12s}" for c in cols))
    for e in sorted(enc, key=lambda e: (e["kind"], e["outcome"])):
        row = []
        for c in cols:
            v = e[c]
            row.append(f"{v:12.2f}" if isinstance(v, float) else f"{str(v):>12s}")
        print(" ".join(row))
    summary = {}
    for kind in ("spider", "bird"):
        es = [e for e in enc if e["kind"] == kind]
        if not es:
            continue

        def med(k, es=es):
            v = [e[k] for e in es if e[k] is not None]
            return float(np.median(v)) if v else None

        summary[kind] = {
            "n": len(es),
            "gf_escapes": sum(e["outcome"] == "gf_escape" for e in es),
            "caught": sum(e["outcome"] == "caught" for e in es),
            **{f"{k}_p50": med(k) for k in cols[2:]},
            "theta_end_p50_caught": float(
                np.median([e["theta_end"] for e in es if e["outcome"] == "caught"] or [np.nan])
            ),
        }
    print(json.dumps(summary, indent=1))
    th_c = float(np.median([e["theta_end"] for e in enc if e["outcome"] == "caught"] or [90.0]))
    ref = reference(b, (8, 14, 20, 30, 40, 60), min(th_c, 90.0), a.ref_trials)
    print(f"reference looms (contact at {min(th_c, 90.0):.0f} deg):", json.dumps(ref, indent=1))
    print("saved", Telemetry.save("approach_curves", {"summary": summary, "reference": ref,
                                                       "encounters": enc}))  # fmt: skip


if __name__ == "__main__":
    main()
