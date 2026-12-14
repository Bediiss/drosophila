"""M2 baseline check: 2-gain fit (LC4, LPLC2) on the current normalised v1, before any new
mechanism.

Usage: uv run python scripts/m2_fit2gain.py configs/m2_fit2gain.yaml

Model: in-degree normalised weights (ADR 0005), w_syn 0.275 mV pinned, NNLS encoder, electrical
jump 8 mV; background per variant (ADR 0006). Same targets as m2_calibrate2.py:
  V. von Reyn 2017 GF Vm (GF spikes blocked) at r/v 20 and 80 ms; ours relative to its own
     pre-loom baseline.
  S. von Reyn 2014 Fig. 1f short-mode % at r/v 8-140 ms vs P(GF spikes after loom onset).
Search: stage 1 scores the gain grid on V; stage 2 scores the top_k on S; loss =
RMSE_V / 0.5 mV + RMSE_S / 0.05. Held out: Vm at r/v 10 and 40 ms (RMSE, peak time, and the
falling phase: Vm 30 ms after von Reyn's peak, relative to the peak). Ablation: the chosen point
rerun with every inhibitory input of the GF silenced (no refit), to show what inhibition
contributes. Output: <output_dir>/<variant>.json and fit2gain.png.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from drosophila.connectome.cache import REPO_ROOT  # noqa: E402
from drosophila.experiments.loom import (  # noqa: E402
    Circuit,
    background_targets,
    first_spike_ms,
    indegree_norm,
    run_loom,
)
from drosophila.experiments.metrics import response_probability  # noqa: E402
from drosophila.sim.encoder import LoomEncoder, vonreyn2017_gf_vm  # noqa: E402
from drosophila.sim.lif import Background, LIFParams  # noqa: E402
from drosophila.sim.stimulus import Loom  # noqa: E402

SHORT_MODE = {8.0: 0.368, 14.0: 0.241, 40.0: 0.210, 70.0: 0.178, 140.0: 0.085}  # vR 2014 Fig 1f
SIGMA_V, SIGMA_S = 0.5, 0.05


class Model:
    def __init__(self, cfg, variant):
        sub = REPO_ROOT / cfg["subgraph_dir"]
        self.nodes = pd.read_parquet(sub / "nodes.parquet")
        edges = pd.read_parquet(sub / "edges.parquet")
        p = LIFParams()
        norm = indegree_norm(cfg["norm"]["n_ref"], cfg["norm"]["n0"])
        self.circ = Circuit.from_tables(
            self.nodes, edges, p, electrical_kick_mv=float(cfg["electrical_kick_mv"]), norm=norm
        )
        b = variant.get("background")
        self.bg = None
        if b:
            self.bg = Background(
                tuple(background_targets(self.circ, self.nodes)),
                float(b["mu_v_mv"]),
                float(b["sigma_v_mv"]),
            )
        gf = set(self.nodes.query("type == 'DNp01'").bodyId)
        inh = edges[edges.bodyId_post.isin(gf) & (edges.sign == -1) & (edges.kind == "chemical")]
        types = sorted(set(inh.type_pre.dropna()))
        self.inh_types = tuple(t for t in types if t in set(self.circ.types))
        self.onset, self.base, self.tail = cfg["onset_ms"], cfg["baseline_ms"], cfg["tail_ms"]

    def loom(self, rv):
        return Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=self.onset)

    def run(self, rv, enc, trials, seed, vm, silence=()):
        lm = self.loom(rv)
        return lm, run_loom(
            self.circ,
            lm,
            enc,
            duration_ms=self.onset + lm.expansion_ms + self.tail,
            n_trials=trials,
            seed=seed,
            block_gf_spikes=vm,
            record_gf_vm=vm,
            background=self.bg,
            silence_types=silence,
        )

    def vm(self, rv, enc, trials, seed, silence=()):
        lm, r = self.run(rv, enc, trials, seed, True, silence)
        ours = r.gf_vm.mean(axis=(1, 2))
        t = r.t_ms
        ours = ours - ours[(t >= self.onset - self.base) & (t < self.onset)].mean()
        ref = vonreyn2017_gf_vm(lm, t, self.circ.params.dt)["vm"]
        win = t >= self.onset
        kp_r, kp_o = int(np.argmax(ref)), int(np.argmax(ours))
        k30 = min(kp_r + round(30 / self.circ.params.dt), len(t) - 1)
        return {
            "rmse_mv": float(np.sqrt(np.mean((ours[win] - ref[win]) ** 2))),
            "peak_ours_mv": float(ours[kp_o]),
            "peak_ref_mv": float(ref[kp_r]),
            "peak_t_ours_rel_coll_ms": float(t[kp_o] - lm.collision_ms),
            "peak_t_ref_rel_coll_ms": float(t[kp_r] - lm.collision_ms),
            "fall_30ms_ours_frac": float(ours[k30] / ours[kp_r]) if ours[kp_r] > 0 else None,
            "fall_30ms_ref_frac": float(ref[k30] / ref[kp_r]),
            "_trace": (t - lm.collision_ms, ours, ref),
        }

    def spikes(self, enc, trials, seed, silence=()):
        gf = self.circ.idx("DNp01")
        out = {}
        for j, rv in enumerate(SHORT_MODE):
            lm, r = self.run(rv, enc, trials, seed + j, False, silence)
            fs = first_spike_ms(r, gf)
            fs = np.where(fs >= self.onset, fs, np.nan)  # only spikes after loom onset
            out[rv] = response_probability(fs)
        err = [out[rv] - SHORT_MODE[rv] for rv in SHORT_MODE]
        x = np.log10(list(SHORT_MODE))
        slope = float(np.polyfit(x, [100 * out[rv] for rv in SHORT_MODE], 1)[0])
        return out, float(np.sqrt(np.mean(np.square(err)))), slope


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    gains = [float(g) for g in cfg["gains_hz"]]
    fig, axes = plt.subplots(
        len(cfg["variants"]), 2, figsize=(10, 3.2 * len(cfg["variants"])), squeeze=False
    )
    for vi, variant in enumerate(cfg["variants"]):
        name = variant["name"]
        m = Model(cfg, variant)
        t0 = time.time()
        stage1 = []
        for k, (g4, g2) in enumerate((a, b) for a in gains for b in gains):
            enc = LoomEncoder(g4, g2, inverse_filter="nnls")
            sc = [m.vm(rv, enc, cfg["trials_vm"], 100 + k) for rv in cfg["vm_fit_rv"]]
            stage1.append(
                {
                    "gain_lc4_hz": g4,
                    "gain_lplc2_hz": g2,
                    "rmse_v": float(np.mean([s["rmse_mv"] for s in sc])),
                }
            )
        s1 = pd.DataFrame(stage1).sort_values("rmse_v")
        print(
            f"[{name}] stage 1 done ({time.time() - t0:.0f} s); best V:\n"
            f"{s1.head(cfg['top_k']).round(3).to_string(index=False)}",
            flush=True,
        )
        stage2 = []
        for _, r in s1.head(cfg["top_k"]).iterrows():
            enc = LoomEncoder(r.gain_lc4_hz, r.gain_lplc2_hz, inverse_filter="nnls")
            p_gf, rmse_s, slope = m.spikes(enc, cfg["trials_spike"], 500)
            stage2.append(
                {
                    **r.to_dict(),
                    "rmse_s": rmse_s,
                    "slope_pct_per_decade": slope,
                    "p_gf": {str(int(k)): v for k, v in p_gf.items()},
                    "loss": r.rmse_v / SIGMA_V + rmse_s / SIGMA_S,
                }
            )
        best = min(stage2, key=lambda d: d["loss"])
        enc = LoomEncoder(best["gain_lc4_hz"], best["gain_lplc2_hz"], inverse_filter="nnls")
        fit_v = {
            str(int(rv)): m.vm(rv, enc, cfg["trials_test"], 900 + i)
            for i, rv in enumerate(cfg["vm_fit_rv"])
        }
        held = {
            str(int(rv)): m.vm(rv, enc, cfg["trials_test"], 950 + i)
            for i, rv in enumerate(cfg["vm_test_rv"])
        }
        abl_v = {
            str(int(rv)): m.vm(rv, enc, cfg["trials_test"], 950 + i, silence=m.inh_types)
            for i, rv in enumerate(cfg["vm_test_rv"])
        }
        abl_p, abl_rmse, abl_slope = m.spikes(enc, cfg["trials_spike"], 500, silence=m.inh_types)
        res = {
            "variant": name,
            "background": variant.get("background"),
            "best": {k: v for k, v in best.items()},
            "stage2": stage2,
            "vm_fit": {k: strip(v) for k, v in fit_v.items()},
            "vm_held_out": {k: strip(v) for k, v in held.items()},
            "ablation_all_gf_inhibitory_inputs_silenced": {
                "n_types": len(m.inh_types),
                "vm_held_out": {k: strip(v) for k, v in abl_v.items()},
                "p_gf": {str(int(k)): v for k, v in abl_p.items()},
                "rmse_s": abl_rmse,
                "slope_pct_per_decade": abl_slope,
            },
            "target_slope_pct_per_decade": float(
                np.polyfit(np.log10(list(SHORT_MODE)), [100 * v for v in SHORT_MODE.values()], 1)[0]
            ),
            "seconds": time.time() - t0,
        }
        (out / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("best", "vm_held_out")}, indent=1), flush=True)
        for c, rv in enumerate(cfg["vm_test_rv"]):
            t, ours, ref = held[str(int(rv))]["_trace"]
            ta, oa, _ = abl_v[str(int(rv))]["_trace"]
            ax = axes[vi, c]
            sel = (t > -Loom(rv_ms=rv).expansion_ms - rv - 50) & (t < 150)
            ax.plot(t[sel], ref[sel], color="#333333", lw=1.5, label="von Reyn 2017 model")
            ax.plot(t[sel], ours[sel], color="#2a6fdb", lw=1.5, label="v1, fitted")
            ax.plot(
                ta[sel],
                oa[sel],
                color="#d1495b",
                lw=1.0,
                ls="--",
                label="v1, GF inhibitory inputs silenced",
            )
            ax.axvline(-rv, color="#999999", lw=0.8)
            ax.set_title(f"{name}: held-out r/v {rv:g} ms", fontsize=9)
            ax.set_ylabel("GF Vm re baseline (mV)")
        axes[vi, 1].legend(fontsize=7, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("time relative to collision (ms)")
    fig.tight_layout()
    fig.savefig(out / "fit2gain.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
