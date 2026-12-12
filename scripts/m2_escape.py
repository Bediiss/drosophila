"""M2: synthetic looms on the MaleCNS escape subgraph — GF spiking, silencing, motor output.

Steps (configs/m2_escape.yaml):
  A. electrical spike transmission: pick the smallest jump (mV) at which TTMn and PSI follow
     GF spikes (the literature reports 1:1 following of GF -> TTM).
  B. r/v sweep x perturbations (control, silence LC4 / LPLC2 / GF), with the calibrated jump:
     GF spike probability, first-spike time, motor spikes; plus GF Vm with spikes blocked.
  C. size-threshold fit (von Reyn 2014) on control first-spike times.
  D. sensitivity: glutamate = +1 (C3), refractory input kept (F2), and no electrical jump.

Writes summary.json, trials.parquet, vm.parquet and figures to the config's output_dir.
Usage: uv run python scripts/m2_escape.py configs/m2_escape.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import (
    Circuit,
    first_spike_ms,
    run_loom,
    spikes_per_trial,
    with_glutamate_sign,
)
from drosophila.experiments.metrics import (
    binomial_ci95,
    effect,
    response_probability,
    size_threshold_fit,
)
from drosophila.sim.encoder import LoomEncoder
from drosophila.sim.lif import LIFParams
from drosophila.sim.stimulus import Loom


def make_loom(cfg, rv):
    lc = cfg["loom"]
    return Loom(rv_ms=rv, start_deg=lc["start_deg"], stop_deg=lc["stop_deg"],
                onset_ms=lc["onset_ms"])  # fmt: skip


def duration(cfg, loom):
    return loom.onset_ms + loom.expansion_ms + cfg["loom"]["tail_ms"]


def following(run, circuit, partner_types, window_ms):
    """Fraction of GF spikes followed by a spike of each partner type within window_ms."""
    res = run.result
    gf = set(circuit.idx("DNp01"))
    out = {}
    for t in partner_types:
        idx = set(circuit.idx(t))
        followed = total = 0
        for tr in range(res.n_trials):
            in_tr = res.trial == tr
            g_steps = res.step[in_tr & np.isin(res.neuron, list(gf))]
            p_steps = np.sort(res.step[in_tr & np.isin(res.neuron, list(idx))])
            for s in g_steps:
                total += 1
                k = np.searchsorted(p_steps, s + 1)  # strictly after the GF spike
                if k < len(p_steps) and (p_steps[k] - s) * res.dt <= window_ms:
                    followed += 1
        out[t] = followed / total if total else float("nan")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cal = json.loads((REPO_ROOT / cfg["calibration_json"]).read_text(encoding="utf-8"))
    enc = LoomEncoder(
        cal["best"]["gain_lc4_hz"],
        cal["best"]["gain_lplc2_hz"],
        inverse_filter=bool(cal["best"].get("inverse_filter", False)),
    )
    # Revised calibrations also fit w_syn (scripts/m2_calibrate2.py); older ones keep Shiu's.
    params = LIFParams()
    if "w_syn_mv" in cal["best"]:
        params = params.with_w_syn(float(cal["best"]["w_syn_mv"]))
    sub = REPO_ROOT / cfg["subgraph_dir"]
    nodes = pd.read_parquet(sub / "nodes.parquet")
    edges = pd.read_parquet(sub / "edges.parquet")
    trials, seed0 = cfg["trials"], cfg["seed"]
    t_start = time.time()
    summary = {
        "encoder_gains_hz": {"LC4": enc.gain_lc4_hz, "LPLC2": enc.gain_lplc2_hz},
        "w_syn_mv": params.w_syn,
        "inverse_filter": enc.inverse_filter,
    }

    # ---- A. electrical jump calibration -------------------------------------------------
    ecfg = cfg["electrical"]
    loom_c = make_loom(cfg, ecfg["calibration_rv_ms"])
    kick_rows, kick = [], None
    for k, mv in enumerate(ecfg["kick_mv_grid"]):
        circ = Circuit.from_tables(nodes, edges, params, electrical_kick_mv=mv)
        run = run_loom(circ, loom_c, enc, duration_ms=duration(cfg, loom_c), n_trials=trials,
                       seed=seed0 + 500 + k)  # fmt: skip
        fol = following(run, circ, ["TTMn", "PSI"], ecfg["follow_window_ms"])
        kick_rows.append({"kick_mv": mv, **{f"follow_{t}": v for t, v in fol.items()}})
        print(f"kick {mv:5.1f} mV: following {fol}", flush=True)
        if kick is None and min(fol.values()) >= ecfg["follow_target"]:
            kick = mv
    summary["electrical_calibration"] = {"grid": kick_rows, "chosen_kick_mv": kick}
    if kick is None:
        kick = max(ecfg["kick_mv_grid"])
        summary["electrical_calibration"]["note"] = "target not reached; using grid maximum"

    # ---- B. r/v sweep x perturbations ---------------------------------------------------
    variants = {"main": dict(edges=edges, kick=kick, keep=False)}
    sens = cfg.get("sensitivity", {})
    if sens.get("glutamate_excitatory"):
        variants["glutamate_plus"] = dict(edges=with_glutamate_sign(edges, 1), kick=kick,
                                          keep=False)  # fmt: skip
    if sens.get("keep_refractory_input"):
        variants["keep_refractory_input"] = dict(edges=edges, kick=kick, keep=True)
    variants["no_electrical"] = dict(edges=edges, kick=None, keep=False)

    motor = cfg["motor_types"]
    rows, vm_rows = [], []
    for vname, v in variants.items():
        circ = Circuit.from_tables(nodes, v["edges"], params, electrical_kick_mv=v["kick"])
        gf = circ.idx("DNp01")
        perts = cfg["perturbations"] if vname == "main" else cfg["perturbations"][:1]
        for p_i, pert in enumerate(perts):
            for r_i, rv in enumerate(cfg["loom"]["rv_ms"]):
                loom = make_loom(cfg, rv)
                sd = seed0 + 1000 * p_i + 10 * r_i
                kw = dict(duration_ms=duration(cfg, loom), n_trials=trials, seed=sd,
                          silence_types=tuple(pert["silence_types"]),
                          drop_refractory_input=not v["keep"])  # fmt: skip
                run = run_loom(circ, loom, enc, **kw)
                fs = first_spike_ms(run, gf)
                base = {"variant": vname, "perturbation": pert["name"], "rv_ms": rv}
                for tr in range(trials):
                    row = {**base, "trial": tr,
                           "gf_first_spike_rel_collision_ms": fs[tr] - loom.collision_ms,
                           "gf_spikes": int(spikes_per_trial(run, gf)[tr])}  # fmt: skip
                    for m in motor:
                        row[f"{m}_spikes"] = int(spikes_per_trial(run, circ.idx(m))[tr])
                    rows.append(row)
                if vname == "main":  # GF Vm with GF spikes blocked
                    vrun = run_loom(circ, loom, enc, block_gf_spikes=True, record_gf_vm=True,
                                    **kw)  # fmt: skip
                    vm = vrun.gf_vm.mean(axis=(1, 2))
                    step = max(1, round(1.0 / circ.params.dt))  # 1 ms resolution
                    for t_ms, val in zip(vrun.t_ms[::step], vm[::step], strict=True):
                        vm_rows.append({**base, "t_rel_collision_ms": t_ms - loom.collision_ms,
                                        "gf_vm_mv": float(val)})  # fmt: skip
                p = response_probability(fs)
                t_first = np.nanmean(fs - loom.collision_ms) if p > 0 else float("nan")
                print(f"{vname:22s} {pert['name']:14s} r/v {rv:4.0f}: P(GF) {p:.2f}  "
                      f"GF first spike {t_first:7.1f} ms re coll.",
                      flush=True)  # fmt: skip

    df = pd.DataFrame(rows)
    df.to_parquet(out / "trials.parquet")
    pd.DataFrame(vm_rows).to_parquet(out / "vm.parquet")

    # ---- C. summaries -------------------------------------------------------------------
    def table(sel):
        g = sel.groupby("rv_ms")
        res = {}
        for rv, d in g:
            fs = d["gf_first_spike_rel_collision_ms"].to_numpy()
            p = response_probability(fs)
            res[str(rv)] = {
                "p_gf": p, "p_gf_ci95": binomial_ci95(p, len(fs)),
                "gf_first_spike_rel_collision_ms_mean": float(np.nanmean(fs)) if p > 0 else None,
                "gf_spikes_mean": float(d["gf_spikes"].mean()),
                **{f"{m}_spikes_mean": float(d[f"{m}_spikes"].mean()) for m in motor},
            }  # fmt: skip
        return res

    main = df[df["variant"] == "main"]
    summary["sweep"] = {
        p: table(main[main["perturbation"] == p]) for p in main["perturbation"].unique()
    }
    for vname in variants:
        if vname != "main":
            sel = df[(df["variant"] == vname) & (df["perturbation"] == "control")]
            summary[f"sensitivity_{vname}"] = table(sel)
    ctrl = main[main["perturbation"] == "control"]
    try:
        fit = size_threshold_fit(ctrl["rv_ms"].to_numpy(),
                                 ctrl["gf_first_spike_rel_collision_ms"].to_numpy())  # fmt: skip
        summary["size_threshold_fit_control"] = fit.__dict__
    except ValueError as e:
        summary["size_threshold_fit_control"] = {"error": str(e)}
    eff = {}
    for pert in [p["name"] for p in cfg["perturbations"][1:]]:
        eff[pert] = {}
        for rv in cfg["loom"]["rv_ms"]:
            a = ctrl[ctrl["rv_ms"] == rv]
            b = main[(main["perturbation"] == pert) & (main["rv_ms"] == rv)]
            eff[pert][str(rv)] = {
                "gf_spikes": effect(a["gf_spikes"].to_numpy(), b["gf_spikes"].to_numpy()),
                **{f"{m}_spikes": effect(a[f"{m}_spikes"].to_numpy(), b[f"{m}_spikes"].to_numpy())
                   for m in motor},
            }  # fmt: skip
    summary["effects_vs_control"] = eff

    # GF Vm with GF spikes blocked: peak and peak time per perturbation and r/v. This is the
    # quantity of the Ache 2019 / von Reyn 2017 predictions (size and velocity components).
    vm_df = pd.DataFrame(vm_rows)
    vm_sum = {}
    for (pert, rv), d in vm_df.groupby(["perturbation", "rv_ms"]):
        k = int(d["gf_vm_mv"].to_numpy().argmax())
        vm_sum.setdefault(pert, {})[str(rv)] = {
            "peak_mv": float(d["gf_vm_mv"].iloc[k]),
            "peak_t_rel_collision_ms": float(d["t_rel_collision_ms"].iloc[k]),
        }
    summary["gf_vm_spikes_blocked"] = vm_sum
    git = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    dirty = bool(subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True).stdout)  # fmt: skip
    summary["provenance"] = {"config": cfg, "git_commit": git, "git_dirty": dirty,
                             "calibration_git_commit": cal.get("git_commit"),
                             "elapsed_s": round(time.time() - t_start, 1)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(
        f"wrote {out.relative_to(REPO_ROOT)}/summary.json ({summary['provenance']['elapsed_s']} s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
