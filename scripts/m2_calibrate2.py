"""M2 revised calibration (owner decision 2026-12-12): fit w_syn and both encoder gains to two
targets together, then test on held-out data.

Fit targets:
  V. von Reyn 2017 GF Vm (GF spikes blocked) at r/v = 20 and 80 ms: RMSE over the loom.
  S. von Reyn 2014 Fig. 1f short-mode % at r/v = 8, 14, 40, 70, 140 ms, compared with
     P(GF spikes during the loom) (assumption G8).
Held out: Vm at r/v = 10 and 40 ms; the size-threshold fit on GF first spikes.

Search (stage 1 is cheap, stage 2 expensive):
  1. For each w_syn factor, a grid over drive = gain × factor (so every w_syn is compared at
     equivalent drive) scored on V only (10 trials).
  2. The TOP_K best of stage 1 for each factor are scored on S (30 trials). The chosen point
     minimises loss = mean RMSE_V / 0.5 mV + RMSE_S / 0.05 (about each target's noise level).
The Poisson kick that makes LC neurons fire stays 68.75 mV (LIFParams.with_w_syn).

Writes data/runs/m2b/calibration.json and calibration.png.
Usage: uv run python scripts/m2_calibrate2.py [--seed S]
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
from drosophila.experiments.loom import Circuit, first_spike_ms, run_loom  # noqa: E402
from drosophila.experiments.metrics import response_probability, size_threshold_fit  # noqa: E402
from drosophila.sim.encoder import LoomEncoder, vonreyn2017_gf_vm  # noqa: E402
from drosophila.sim.lif import LIFParams  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402

W_SYN_BASE = 0.275
W_FACTORS = [0.5, 0.7, 1.0, 1.4, 2.0]
DRIVE_MULT = (0.5, 0.7, 1.0, 1.4, 2.0)
# --inverse-filter run (2026-12-12): one more weight step past the previous best (x2.0, grid
# edge), and drive shifted down a step, because the inverse filter adds drive.
W_FACTORS_INV = [0.5, 0.7, 1.0, 1.4, 2.0, 2.8]
DRIVE_MULT_INV = (0.35, 0.5, 0.7, 1.0, 1.4)
VM_FIT_RV, VM_TEST_RV = [20.0, 80.0], [10.0, 40.0]
# von Reyn et al. 2014 Fig. 1f, read from the figure's vector points (validation_targets.md)
SHORT_MODE = {8.0: 0.368, 14.0: 0.241, 40.0: 0.210, 70.0: 0.178, 140.0: 0.085}
SIGMA_V, SIGMA_S, TOP_K = 0.5, 0.05, 3
ONSET, TAIL = 200.0, 300.0
SUBGRAPH = REPO_ROOT / "data" / "processed" / "escape_subgraph"
OUT_PLAIN = REPO_ROOT / "data" / "runs" / "m2b"
OUT_INV = REPO_ROOT / "data" / "runs" / "m2c"


def vm_score(circuit, rv, enc, trials, seed):
    loom = Loom(rv_ms=rv, onset_ms=ONSET)
    run = run_loom(circuit, loom, enc, duration_ms=ONSET + loom.expansion_ms + TAIL,
                   n_trials=trials, seed=seed, block_gf_spikes=True, record_gf_vm=True)  # fmt: skip
    ours = run.gf_vm.mean(axis=(1, 2))
    ref = vonreyn2017_gf_vm(loom, run.t_ms, circuit.params.dt)["vm"]
    win = run.t_ms >= ONSET
    return {
        "rmse_mv": float(np.sqrt(np.mean((ours[win] - ref[win]) ** 2))),
        "peak_mv_ours": float(ours.max()), "peak_mv_ref": float(ref.max()),
        "peak_t_rel_collision_ours_ms": float(run.t_ms[np.argmax(ours)] - loom.collision_ms),
        "peak_t_rel_collision_ref_ms": float(run.t_ms[np.argmax(ref)] - loom.collision_ms),
        "pearson_r": float(np.corrcoef(ours[win], ref[win])[0, 1]),
        "_trace": (run.t_ms - loom.collision_ms, ours, ref),
    }  # fmt: skip


def spike_score(circuit, enc, trials, seed):
    per_rv, firsts = {}, {}
    gf = circuit.idx("DNp01")
    for j, rv in enumerate(SHORT_MODE):
        loom = Loom(rv_ms=rv, onset_ms=ONSET)
        run = run_loom(circuit, loom, enc, duration_ms=ONSET + loom.expansion_ms + TAIL,
                       n_trials=trials, seed=seed + j)  # fmt: skip
        fs = first_spike_ms(run, gf)
        per_rv[str(int(rv))] = response_probability(fs)
        firsts[rv] = fs - loom.collision_ms
    err = [per_rv[str(int(rv))] - target for rv, target in SHORT_MODE.items()]
    return per_rv, float(np.sqrt(np.mean(np.square(err)))), firsts


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--inverse-filter",
        action="store_true",
        help="encoder rates through the inverse GF synaptic filter (-> data/runs/m2c)",
    )
    args = ap.parse_args()
    inv = args.inverse_filter
    global OUT
    OUT = OUT_INV if inv else OUT_PLAIN
    OUT.mkdir(parents=True, exist_ok=True)
    w_factors = W_FACTORS_INV if inv else W_FACTORS
    mult = DRIVE_MULT_INV if inv else DRIVE_MULT
    drive_lc4 = [0.15 * m for m in mult]  # gain x factor, Hz
    drive_lplc2 = [0.6 * m for m in mult]
    t0 = time.time()
    base = LIFParams()

    stage1 = []
    for f in w_factors:
        circuit = Circuit.load(SUBGRAPH, base.with_w_syn(W_SYN_BASE * f))
        for k, (d4, d2) in enumerate(itertools.product(drive_lc4, drive_lplc2)):
            enc = LoomEncoder(d4 / f, d2 / f, inverse_filter=inv)
            v = [vm_score(circuit, rv, enc, 10, args.seed + 100 * k + i)
                 for i, rv in enumerate(VM_FIT_RV)]  # fmt: skip
            row = {"w_factor": f, "gain_lc4_hz": enc.gain_lc4_hz,
                   "gain_lplc2_hz": enc.gain_lplc2_hz,
                   "rmse_v_mv": float(np.mean([x["rmse_mv"] for x in v]))}  # fmt: skip
            stage1.append(row)
            print(f"[1] w x{f:3.1f} LC4 {enc.gain_lc4_hz:6.3f} LPLC2 {enc.gain_lplc2_hz:6.3f} Hz:"
                  f" RMSE_V {row['rmse_v_mv']:.3f} mV", flush=True)  # fmt: skip

    stage2 = []
    for f in w_factors:
        rows = sorted([r for r in stage1 if r["w_factor"] == f], key=lambda r: r["rmse_v_mv"])
        circuit = Circuit.load(SUBGRAPH, base.with_w_syn(W_SYN_BASE * f))
        for m, r in enumerate(rows[:TOP_K]):
            enc = LoomEncoder(r["gain_lc4_hz"], r["gain_lplc2_hz"], inverse_filter=inv)
            p, rmse_s, _ = spike_score(circuit, enc, 30, args.seed + 50_000 + 100 * m)
            loss = r["rmse_v_mv"] / SIGMA_V + rmse_s / SIGMA_S
            stage2.append({**r, "p_gf": p, "rmse_s": rmse_s, "loss": loss})
            print(f"[2] w x{f:3.1f} LC4 {r['gain_lc4_hz']:6.3f} LPLC2 {r['gain_lplc2_hz']:6.3f}: "
                  f"P(GF) {p}  RMSE_S {rmse_s:.3f}  loss {loss:.2f}", flush=True)  # fmt: skip

    best = min(stage2, key=lambda r: r["loss"])
    params = base.with_w_syn(W_SYN_BASE * best["w_factor"])
    circuit = Circuit.load(SUBGRAPH, params)
    enc = LoomEncoder(best["gain_lc4_hz"], best["gain_lplc2_hz"], inverse_filter=inv)
    print(f"\nbest: w_syn {params.w_syn:.4f} mV (x{best['w_factor']}), "
          f"LC4 {enc.gain_lc4_hz:.3f} Hz, LPLC2 {enc.gain_lplc2_hz:.3f} Hz, "
          f"loss {best['loss']:.2f}")  # fmt: skip

    # Evaluation with 30 trials: fit speeds and held-out speeds for Vm; spiking again with a
    # fresh seed; size-threshold fit on the first spikes (held out).
    evaluation, traces = {}, {}
    for j, rv in enumerate(sorted(VM_FIT_RV + VM_TEST_RV)):
        sc = vm_score(circuit, rv, enc, 30, args.seed + 90_000 + j)
        evaluation[str(int(rv))] = {**strip(sc), "role": "fit" if rv in VM_FIT_RV else "held out"}
        traces[rv] = sc["_trace"]
        print(f"Vm r/v {rv:4.0f} ({evaluation[str(int(rv))]['role']}): {strip(sc)}")
    p_eval, rmse_s_eval, firsts = spike_score(circuit, enc, 30, args.seed + 95_000)
    rv_all = np.concatenate([np.full(len(v), rv) for rv, v in firsts.items()])
    t_all = np.concatenate(list(firsts.values()))
    try:
        thr = size_threshold_fit(rv_all, t_all).__dict__
    except ValueError as e:
        thr = {"error": str(e)}
    print(f"spiking (fresh seed): {p_eval}, RMSE_S {rmse_s_eval:.3f}; size-threshold fit {thr}")

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), dpi=150)
    for ax, (rv, (tc, ours, ref)) in zip(axes[:4], sorted(traces.items()), strict=True):
        ax.plot(tc, ref, color="#191919", lw=2, label="von Reyn 2017 model")
        ax.plot(tc, ours, color="#257de0", lw=2, label="our network (GF spikes blocked)")
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        role = "fit" if rv in VM_FIT_RV else "held out"
        ax.set_title(f"GF Vm, r/v = {rv:.0f} ms ({role})", fontsize=9, loc="left")
        ax.set_xlim(-max(600, 12 * rv), 300)
        ax.set_xlabel("time relative to collision (ms)", fontsize=8, color="#666666")
    axes[0].set_ylabel("mV re rest", fontsize=9, color="#666666")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    ax = axes[4]
    rvs = list(SHORT_MODE)
    ax.plot(rvs, [100 * SHORT_MODE[r] for r in rvs], "o-", color="#191919",
            label="von Reyn 2014: % short-mode escapes")  # fmt: skip
    ax.plot(rvs, [100 * p_eval[str(int(r))] for r in rvs], "s-", color="#257de0",
            label="ours: % trials with a GF spike")  # fmt: skip
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("r/v (ms), faster looms to the right", fontsize=8, color="#666666")
    ax.set_title("GF spiking vs loom speed (fit)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7)
    for a in axes:
        a.tick_params(labelsize=7, colors="#666666")
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    tag = " (inverse-filter encoder)" if inv else ""
    title = (
        f"Revised calibration{tag}: w_syn {params.w_syn:.3f} mV, LC4 {enc.gain_lc4_hz:.3f} Hz, "
        f"LPLC2 {enc.gain_lplc2_hz:.3f} Hz (fit: Vm at r/v 20 & 80 + spiking; "
        f"held out: Vm at 10 & 40)"
    )
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "calibration.png")

    git = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    (OUT / "calibration.json").write_text(json.dumps({
        "targets": {"vm_fit_rv_ms": VM_FIT_RV, "vm_test_rv_ms": VM_TEST_RV,
                    "short_mode_vr2014": {str(int(k)): v for k, v in SHORT_MODE.items()}},
        "loss": {"sigma_v_mv": SIGMA_V, "sigma_s": SIGMA_S, "top_k": TOP_K},
        "best": {**best, "w_syn_mv": params.w_syn, "inverse_filter": inv},
        "evaluation_30_trials": {"vm": evaluation, "p_gf": p_eval, "rmse_s": rmse_s_eval,
                                 "size_threshold_fit": thr},
        "stage1": stage1, "stage2": stage2, "git_commit": git,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2, default=str), encoding="utf-8")  # fmt: skip
    print(f"wrote {OUT.relative_to(REPO_ROOT)}/calibration.json ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
