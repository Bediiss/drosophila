"""M4 step 3: M3's E1_control rerun open loop with the causal encoder (brain only).

Same job seeds, chunks and trial counts as configs/m3_suite.yaml; only the encoder differs (frozen
NNLS -> causal, ADR 0012). Separates the encoder's effect from the closed loop's.
Usage: uv run python scripts/m4_causal_e1.py   ->  data/runs/m4/causal_e1/summary.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from drosophila.body.closed_loop import causal_encoder
from drosophila.experiments.baseline import load_baseline
from drosophila.experiments.loom import GF_TYPE, run_loom
from drosophila.experiments.metrics import binomial_ci95
from drosophila.experiments.suite import job_seed
from drosophila.sim.stimulus import Loom

torch.set_num_threads(16)
b = load_baseline()
cfg = yaml.safe_load(Path("configs/m3_suite.yaml").read_text(encoding="utf-8"))
ce = causal_encoder(b)


class Adapter:
    def rates(self, loom, t, dt):
        return ce.rates_from_theta(loom.theta(t))


gf = b.circuit.idx(GF_TYPE)
dt = b.circuit.params.dt
m3 = pd.read_parquet("data/runs/m3/m3_full_20261215/trials.parquet")
m3 = m3[m3.experiment == "E1_control"]
out = {}
for rv in cfg["experiments"]["E1_control"]["rv_ms"]:
    lm = Loom(rv_ms=float(rv), start_deg=10, stop_deg=90, onset_ms=cfg["onset_ms"])
    firsts = []
    for c in range(2):
        seed = job_seed(int(cfg["seed"]), "E1_control", "control", float(rv), c)
        r = run_loom(
            b.circuit,
            lm,
            Adapter(),
            duration_ms=cfg["onset_ms"] + lm.expansion_ms + cfg["tail_ms"],
            n_trials=150,
            seed=seed,
            v_th_mv=b.v_th_mv,
            background=b.background,
        )
        res = r.result
        sel = np.isin(res.neuron, gf) & (res.step * dt >= cfg["onset_ms"])
        f = np.full(150, np.nan)
        for tr, st in zip(res.trial[sel], res.step[sel], strict=True):
            f[tr] = np.nanmin([f[tr], st * dt])
        firsts.append(f)
    f = np.concatenate(firsts)
    p = float(np.mean(~np.isnan(f)))
    o = m3[m3.rv_ms == float(rv)]
    po = float(o.responded.mean())
    tre = f[~np.isnan(f)] - lm.collision_ms
    treo = (o.first_gf_spike_ms - o.collision_ms).dropna()
    out[rv] = dict(
        p_gf_causal=p,
        ci=binomial_ci95(p, 300),
        p_gf_nnls_m3=po,
        ci_m3=binomial_ci95(po, len(o)),
        median_first_gf_re_coll_causal=float(np.median(tre)),
        median_first_gf_re_coll_nnls=float(treo.median()),
    )
    print(rv, json.dumps(out[rv]), flush=True)
Path("data/runs/m4/causal_e1").mkdir(parents=True, exist_ok=True)
Path("data/runs/m4/causal_e1/summary.json").write_text(json.dumps(out, indent=1))
