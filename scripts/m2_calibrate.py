"""M2 step 3: fit the two encoder gains to the von Reyn 2017 GF Vm at r/v = 40 ms, then test
on held-out r/v (10, 20, 80 ms) without refitting.

Our GF Vm = mean over trials and both GFs of (v − v_rest), with GF spiking blocked (as a
recording with spikes blocked). Target = von Reyn 2017 linear model (sim/encoder.py).
Error = RMSE over the loom (onset to 300 ms after it stops at 90°).

Writes data/runs/m2/calibration.json and calibration.png.
Usage: uv run python scripts/m2_calibrate.py [--trials N] [--seed S]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from drosophila.connectome.cache import REPO_ROOT  # noqa: E402
from drosophila.experiments.loom import Circuit, run_loom  # noqa: E402
from drosophila.sim.encoder import LoomEncoder, vonreyn2017_gf_vm  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402

FIT_RV = 40.0
TEST_RV = [10.0, 20.0, 80.0]
ONSET, TAIL = 200.0, 300.0
# Coarse grid, plus a finer grid around and beyond the coarse optimum (LC4 0.1, LPLC2 0.8 Hz,
# which sat on the coarse grid's edge in the first run).
GRID_LC4 = sorted({0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 0.075, 0.125})
GRID_LPLC2 = sorted({0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 0.7, 0.9, 1.0, 1.2, 1.5})
NEAR_BEST = 0.05  # identifiability: grid points within 5% of the best fit error
OUT = REPO_ROOT / "data" / "runs" / "m2"


def trace(circuit, rv, enc, trials, seed):
    loom = Loom(rv_ms=rv, onset_ms=ONSET)
    dur = ONSET + loom.expansion_ms + TAIL
    run = run_loom(circuit, loom, enc, duration_ms=dur, n_trials=trials, seed=seed,
                   block_gf_spikes=True, record_gf_vm=True)  # fmt: skip
    ours = run.gf_vm.mean(axis=(1, 2))
    ref = vonreyn2017_gf_vm(loom, run.t_ms, circuit.params.dt)["vm"]
    win = run.t_ms >= ONSET
    return run.t_ms, ours, ref, win, loom


def score(t, ours, ref, win, loom):
    rmse = float(np.sqrt(np.mean((ours[win] - ref[win]) ** 2)))
    # time to collision of the peak (negative = before collision), as von Reyn's "peak time"
    t_peak_ours = float(t[np.argmax(ours)] - loom.collision_ms)
    t_peak_ref = float(t[np.argmax(ref)] - loom.collision_ms)
    return {"rmse_mv": rmse, "peak_mv_ours": float(ours.max()), "peak_mv_ref": float(ref.max()),
            "peak_t_rel_collision_ours_ms": t_peak_ours,
            "peak_t_rel_collision_ref_ms": t_peak_ref,
            "pearson_r": float(np.corrcoef(ours[win], ref[win])[0, 1])}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    circuit = Circuit.load(REPO_ROOT / "data" / "processed" / "escape_subgraph")
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    grid = []
    for k, (g4, g2) in enumerate(itertools.product(GRID_LC4, GRID_LPLC2)):
        t, ours, ref, win, loom = trace(circuit, FIT_RV, LoomEncoder(g4, g2), args.trials,
                                        args.seed + k)  # fmt: skip
        s = score(t, ours, ref, win, loom)
        grid.append({"gain_lc4_hz": g4, "gain_lplc2_hz": g2, **s})
        print(f"LC4 {g4:5.2f} LPLC2 {g2:5.2f}: rmse {s['rmse_mv']:.3f} mV  "
              f"peak {s['peak_mv_ours']:.2f}/{s['peak_mv_ref']:.2f} mV", flush=True)  # fmt: skip
    best = min(grid, key=lambda r: r["rmse_mv"])
    enc = LoomEncoder(best["gain_lc4_hz"], best["gain_lplc2_hz"])
    print(f"\nbest: LC4 {enc.gain_lc4_hz} Hz, LPLC2 {enc.gain_lplc2_hz} Hz "
          f"(rmse {best['rmse_mv']:.3f} mV)")  # fmt: skip

    held_out, traces = {}, {}
    for j, rv in enumerate([FIT_RV, *TEST_RV]):
        t, ours, ref, win, loom = trace(circuit, rv, enc, 30, args.seed + 10_000 + j)
        held_out[str(int(rv))] = score(t, ours, ref, win, loom)
        traces[rv] = (t - loom.collision_ms, ours, ref)
        print(f"r/v {rv:4.0f} ms: {held_out[str(int(rv))]}")

    # Identifiability (post hoc, NOT used to choose the gains): how do near-equivalent fits at
    # r/v = 40 ms behave on the held-out r/v?
    near = [r for r in grid if r["rmse_mv"] <= best["rmse_mv"] * (1 + NEAR_BEST)]
    ridge = []
    for m, r in enumerate(sorted(near, key=lambda r: r["rmse_mv"])):
        e = LoomEncoder(r["gain_lc4_hz"], r["gain_lplc2_hz"])
        row = {"gain_lc4_hz": e.gain_lc4_hz, "gain_lplc2_hz": e.gain_lplc2_hz,
               "rmse_fit_mv": r["rmse_mv"]}  # fmt: skip
        for j, rv in enumerate(TEST_RV):
            t, ours, ref, win, loom = trace(circuit, rv, e, 30, args.seed + 20_000 + 10 * m + j)
            sc = score(t, ours, ref, win, loom)
            keys = ("rmse_mv", "peak_mv_ours", "peak_mv_ref",
                    "peak_t_rel_collision_ours_ms", "peak_t_rel_collision_ref_ms")  # fmt: skip
            row[f"rv{int(rv)}"] = {k: sc[k] for k in keys}
        ridge.append(row)
        print(
            f"near-best LC4 {e.gain_lc4_hz} LPLC2 {e.gain_lplc2_hz}: held-out rmse "
            + ", ".join(f"r/v {int(rv)} {row[f'rv{int(rv)}']['rmse_mv']:.2f}" for rv in TEST_RV)
        )

    # Figure: our GF Vm vs von Reyn 2017, aligned to collision time.
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True, dpi=150)
    for ax, (rv, (tc, ours, ref)) in zip(axes, sorted(traces.items()), strict=True):
        ax.plot(tc, ref, color="#191919", lw=2, label="von Reyn 2017 model")
        ax.plot(tc, ours, color="#257de0", lw=2, label="our network (GF spikes blocked)")
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        tag = "fit" if rv == FIT_RV else "held out"
        ax.set_title(f"r/v = {rv:.0f} ms ({tag})", fontsize=10, color="#191919", loc="left")
        ax.set_xlim(-max(600, 12 * rv), 300)
        ax.set_xlabel("time relative to collision (ms)", fontsize=8, color="#666666")
        ax.tick_params(labelsize=8, colors="#666666")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("GF Vm re rest (mV)", fontsize=9, color="#666666")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"GF membrane potential during a loom: our MaleCNS network vs von Reyn 2017 "
                 f"(gains fit at r/v = 40 ms only: LC4 {enc.gain_lc4_hz} Hz, LPLC2 "
                 f"{enc.gain_lplc2_hz} Hz)", fontsize=10, x=0.01, ha="left")  # fmt: skip
    fig.text(0.01, 0.005, "Mean of 30 trials and both GFs. Loom: 10° to 90°, then hold. "
             "Encoder rates are per neuron, shared by all LC4 / all LPLC2.", fontsize=7,
             color="#666666")  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "calibration.png")

    git = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    (OUT / "calibration.json").write_text(json.dumps({
        "fit_rv_ms": FIT_RV, "grid_lc4_hz": GRID_LC4, "grid_lplc2_hz": GRID_LPLC2,
        "trials_grid": args.trials, "seed": args.seed, "best": best,
        "evaluation_30_trials": held_out, "near_best_post_hoc": ridge, "grid": grid,
        "git_commit": git,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")  # fmt: skip
    print(f"wrote {OUT.relative_to(REPO_ROOT)}/calibration.json, calibration.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
