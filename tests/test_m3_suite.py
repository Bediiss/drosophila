import sys

import pandas as pd
import pytest
import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.loom import INDEGREE_TABLE
from drosophila.experiments.suite import job_seed, make_jobs, resolve_config

DATA = (REPO_ROOT / "data/processed/escape_subgraph/nodes.parquet").exists() and (
    REPO_ROOT / INDEGREE_TABLE
).exists()
CFG = yaml.safe_load((REPO_ROOT / "configs/m3_suite.yaml").read_text(encoding="utf-8"))


def test_job_seeds_are_stable_and_distinct():
    a = job_seed(1, "E1_control", "control", 8.0, 0)
    assert a == job_seed(1, "E1_control", "control", 8.0, 0)
    assert a != job_seed(1, "E1_control", "control", 8.0, 1)
    assert a != job_seed(2, "E1_control", "control", 8.0, 0)


def test_full_suite_jobs_cover_the_plan():
    jobs = make_jobs(resolve_config(CFG, smoke=False))
    by = pd.DataFrame([j.__dict__ for j in jobs])
    trials = by.groupby(["experiment", "condition", "rv_ms"], dropna=False).trials.sum()
    assert trials.loc[("E1_control", "control", 140.0)] == 300
    assert set(by[by.experiment == "E3_silencing"].condition) == {
        "silence_LC4",
        "silence_LPLC2",
        "silence_GF",
    }
    assert by[by.experiment.isin(["E1_peak", "E2_voltage"])].block_gf.all()
    assert not by[by.experiment.isin(["E1_peak", "E2_voltage"])].gf_noise.any()
    assert len({j.seed for j in jobs}) == len(jobs)
    assert by.trials.max() <= CFG["chunk_trials"]


def test_smoke_preset_shrinks_the_suite():
    smoke = resolve_config(CFG, smoke=True)
    assert smoke["experiments"]["E1_control"]["trials"] == 10
    assert len(make_jobs(smoke)) < len(make_jobs(resolve_config(CFG, smoke=False)))


@pytest.mark.skipif(not DATA, reason="needs data/ (processed subgraph, in-degree table)")
def test_tiny_suite_is_identical_for_1_and_2_workers(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from m3_run import run

    tiny = {
        **CFG,
        "smoke": {
            "chunk_trials": 3,
            "experiments": {
                "E1_control": {"rv_ms": [8], "trials": 3},
                "E1_peak": {"rv_ms": [], "trials": 1},
                "E2_voltage": {"rv_ms": [8], "trials": 2},
                "E3_silencing": {"conditions": {}, "rv_ms": [], "trials": 1},
                "E4_rest": {"duration_ms": 100, "trials": 2},
            },
        },
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(tiny), encoding="utf-8")
    a = run(path, True, 1, "w1", True, out_root=tmp_path)
    b = run(path, True, 2, "w2", True, out_root=tmp_path)
    for f in ("trials", "spikes", "vm"):
        assert pd.read_parquet(a / f"{f}.parquet").equals(pd.read_parquet(b / f"{f}.parquet"))
    t = pd.read_parquet(a / "trials.parquet")
    for col in ("loom_onset_ms", "loom_stop_ms", "collision_ms", "responded", "false_alarm"):
        assert col in t
    s = pd.read_parquet(a / "spikes.parquet")
    assert set(s.columns) >= {
        "experiment",
        "condition",
        "rv_ms",
        "trial",
        "cell_type",
        "body_id",
        "side",
        "t_ms",
        "t_rel_collision_ms",
    }
    m = yaml.safe_load((a / "manifest.json").read_text(encoding="utf-8"))
    assert m["smoke"] is True and "git_dirty" in m and m["n_jobs"] == 3

    from drosophila.experiments.report import build_report

    summary = build_report(a)
    assert (a / "report.md").exists() and (a / "summary.json").exists()
    for f in ("p_gf_vs_rv", "vm_traces", "silencing", "motor_latency"):
        assert (a / "figures" / f"{f}.png").exists()
    assert summary["E4"]["rest"]["gf_spikes"] == 0
