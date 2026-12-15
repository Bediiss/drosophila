"""M3 experiment suite: jobs, deterministic seeds, parallel execution, trial-level outputs.

Read-only on the model: every job builds the frozen M2 baseline with `load_baseline()`.
A job is one (experiment, condition, r/v, trial chunk). Its seed comes from that identity, so
results don't depend on the number of worker processes or the order jobs run in.

Outputs (see docs/m3_outputs.md): spikes of the GF, TTMn, PSI and DLMn cells per trial,
one row per trial with stimulus alignment fields, and trial-mean GF Vm for blocked runs.
"""

from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_TYPES = {
    "DNp01": "GF",
    "TTMn": "TTMn",
    "PSI": "PSI",
    "DLMn a, b": "DLMn",
    "DLMn c-f": "DLMn",
}


@dataclass(frozen=True)
class Job:
    experiment: str  # E1_control, E1_peak, E2_voltage, E3_silencing, E4_rest
    condition: str
    rv_ms: float | None
    chunk: int
    trials: int
    trial_offset: int
    seed: int
    silence: tuple[str, ...] = ()
    block_gf: bool = False
    gf_noise: bool = True
    duration_ms: float | None = None  # rest only


def job_seed(base: int, experiment: str, condition: str, rv_ms, chunk: int) -> int:
    key = f"{base}|{experiment}|{condition}|{rv_ms}|{chunk}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") & 0x7FFFFFFF


def resolve_config(cfg: dict, smoke: bool) -> dict:
    """The config with the smoke preset applied (smoke values replace the full ones)."""
    if not smoke:
        return cfg
    out = {**cfg, "chunk_trials": cfg["smoke"].get("chunk_trials", cfg["chunk_trials"])}
    out["experiments"] = {
        k: {**v, **cfg["smoke"]["experiments"].get(k, {})} for k, v in cfg["experiments"].items()
    }
    return out


def make_jobs(cfg: dict) -> list[Job]:
    ex, base, chunk = cfg["experiments"], int(cfg["seed"]), int(cfg["chunk_trials"])
    jobs: list[Job] = []

    def add(name, cond, rv, trials, **kw):
        for c, start in enumerate(range(0, trials, chunk)):
            n = min(chunk, trials - start)
            jobs.append(Job(name, cond, rv, c, n, start, job_seed(base, name, cond, rv, c), **kw))

    for rv in ex["E1_control"]["rv_ms"]:
        add("E1_control", "control", float(rv), ex["E1_control"]["trials"])
    for rv in ex["E1_peak"]["rv_ms"]:
        add(
            "E1_peak",
            "control_blocked_noise_free",
            float(rv),
            ex["E1_peak"]["trials"],
            block_gf=True,
            gf_noise=False,
        )
    for rv in ex["E2_voltage"]["rv_ms"]:
        add(
            "E2_voltage",
            "control_blocked_noise_free",
            float(rv),
            ex["E2_voltage"]["trials"],
            block_gf=True,
            gf_noise=False,
        )
    for cond, types in ex["E3_silencing"]["conditions"].items():
        for rv in ex["E3_silencing"]["rv_ms"]:
            add("E3_silencing", cond, float(rv), ex["E3_silencing"]["trials"], silence=tuple(types))
    r = ex["E4_rest"]
    add("E4_rest", "rest", None, r["trials"], duration_ms=float(r["duration_ms"]))
    # longest jobs first, for better load balance
    return sorted(jobs, key=lambda j: -(j.trials * (j.duration_ms or (j.rv_ms or 0) * 11)))


# ---- worker side ------------------------------------------------------------------------
_BASELINE = None
_CELLS = None


def _worker_init(threads: int, baseline_config: str) -> None:
    import torch

    torch.set_num_threads(threads)
    _load(baseline_config)


def _load(baseline_config: str):
    global _BASELINE, _CELLS
    if _BASELINE is None:
        from drosophila.experiments.baseline import load_baseline

        _BASELINE = load_baseline(baseline_config)
        nodes = pd.read_parquet(_repo() / _BASELINE.config["subgraph_dir"] / "nodes.parquet")
        ids = _BASELINE.circuit.built.ids
        info = nodes.set_index("bodyId").reindex(ids)
        side = info.instance.fillna("").map(lambda s: (re.search(r"_([LR])$", s) or [None, ""])[1])
        _CELLS = pd.DataFrame(
            {
                "index": np.arange(len(ids)),
                "body_id": ids,
                "cell_type": info["type"].map(OUTPUT_TYPES).to_numpy(),
                "side": side.to_numpy(),
            }
        ).dropna(subset=["cell_type"])
    return _BASELINE, _CELLS


def _repo() -> Path:
    from drosophila.connectome.cache import REPO_ROOT

    return REPO_ROOT


def run_job(job: Job, baseline_config: str, onset_ms: float, tail_ms: float) -> dict:
    """Simulate one job; return trial records, output-cell spikes and (blocked runs) Vm."""
    from drosophila.experiments.loom import run_loom
    from drosophila.sim.stimulus import Loom

    b, cells = _load(baseline_config)
    circ = b.circuit
    dt = circ.params.dt
    meta = {"experiment": job.experiment, "condition": job.condition, "rv_ms": job.rv_ms}
    if job.experiment == "E4_rest":
        steps = round(job.duration_ms / dt)
        res, _ = circ.built.net.run(
            steps, n_trials=job.trials, seed=job.seed, background=b.background, v_th_mv=b.v_th_mv
        )
        onset = stop = coll = np.nan
        duration = job.duration_ms
        vm = None
    else:
        lm = Loom(rv_ms=job.rv_ms, start_deg=10, stop_deg=90, onset_ms=onset_ms)
        duration = onset_ms + lm.expansion_ms + tail_ms
        run = run_loom(
            circ,
            lm,
            b.encoder,
            duration_ms=duration,
            n_trials=job.trials,
            seed=job.seed,
            silence_types=job.silence,
            block_gf_spikes=job.block_gf,
            record_gf_vm=job.block_gf,
            v_th_mv=b.v_th_mv,
            background=b.background if job.gf_noise else None,
        )
        res = run.result
        onset, coll = onset_ms, lm.collision_ms
        stop = coll - job.rv_ms
        vm = None
        if job.block_gf:
            v = run.gf_vm  # (steps, trials, 2) mV re rest
            vm = pd.DataFrame(
                {
                    **meta,
                    "chunk": job.chunk,
                    "n_trials": job.trials,
                    "t_ms": run.t_ms,
                    "t_rel_collision_ms": run.t_ms - coll,
                    "vm_sum_gf_r": v[:, :, 0].sum(axis=1),
                    "vm_sum_gf_l": v[:, :, 1].sum(axis=1),
                }
            )
    t = res.step * dt
    trial = res.trial + job.trial_offset
    sel = np.isin(res.neuron, cells["index"].to_numpy())
    c = cells.set_index("index").loc[res.neuron[sel]]
    spikes = pd.DataFrame(
        {
            **meta,
            "trial": trial[sel],
            "cell_type": c.cell_type.to_numpy(),
            "body_id": c.body_id.to_numpy(),
            "side": c.side.to_numpy(),
            "t_ms": t[sel],
            "t_rel_collision_ms": t[sel] - coll,
        }
    )
    rows = []
    for k in range(job.trials):
        s = spikes[spikes.trial == job.trial_offset + k]
        gf = s[s.cell_type == "GF"]
        after = gf[gf.t_ms >= onset] if not np.isnan(onset) else gf
        rows.append(
            {
                **meta,
                "trial": job.trial_offset + k,
                "seed": job.seed,
                "chunk": job.chunk,
                "loom_onset_ms": onset,
                "loom_stop_ms": stop,
                "collision_ms": coll,
                "duration_ms": duration,
                "responded": bool(len(after)) if not np.isnan(onset) else False,
                "first_gf_spike_ms": after.t_ms.min() if len(after) else np.nan,
                "n_gf_spikes": int(len(after)),
                "max_spikes_per_gf": int(after.groupby("body_id").size().max())
                if len(after)
                else 0,
                "false_alarm": bool(len(gf[gf.t_ms < onset]))
                if not np.isnan(onset)
                else bool(len(gf)),
                "n_ttmn": int((s.cell_type == "TTMn").sum()),
                "n_psi": int((s.cell_type == "PSI").sum()),
                "n_dlmn": int((s.cell_type == "DLMn").sum()),
            }
        )
    return {"job": asdict(job), "trials": pd.DataFrame(rows), "spikes": spikes, "vm": vm}


def run_suite(
    jobs: list[Job], baseline_config: str, onset_ms: float, tail_ms: float, workers: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Run all jobs; returns (trials, spikes, vm, threads per worker). Deterministic for any
    number of workers."""
    threads = min(5, max(1, (os.cpu_count() or 1) // max(workers, 1)))
    if workers > 1:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(threads)
        with ProcessPoolExecutor(
            workers, initializer=_worker_init, initargs=(threads, baseline_config)
        ) as ex:
            futs = [ex.submit(run_job, j, baseline_config, onset_ms, tail_ms) for j in jobs]
            outs = [f.result() for f in futs]
    else:
        import torch

        threads = torch.get_num_threads()
        outs = [run_job(j, baseline_config, onset_ms, tail_ms) for j in jobs]
    order = ["experiment", "condition", "rv_ms", "trial"]
    trials = pd.concat([o["trials"] for o in outs]).sort_values(order, na_position="first")
    spikes = pd.concat([o["spikes"] for o in outs])
    spikes = spikes.sort_values(order + ["t_ms", "body_id"], na_position="first")
    vms = [o["vm"] for o in outs if o["vm"] is not None]
    vm = pd.DataFrame()
    if vms:
        v = pd.concat(vms)
        g = v.groupby(["experiment", "condition", "rv_ms", "t_ms"], as_index=False).agg(
            t_rel_collision_ms=("t_rel_collision_ms", "first"),
            n=("n_trials", "sum"),
            sum_r=("vm_sum_gf_r", "sum"),
            sum_l=("vm_sum_gf_l", "sum"),
        )
        g["vm_gf_r_mv"] = g.sum_r / g.n
        g["vm_gf_l_mv"] = g.sum_l / g.n
        vm = g.drop(columns=["sum_r", "sum_l"]).rename(columns={"n": "n_trials"})
    return (
        trials.reset_index(drop=True),
        spikes.reset_index(drop=True),
        vm.reset_index(drop=True),
        threads,
    )
