"""M3: run the experiment suite on the frozen M2 baseline and write a reproducible run folder.

Usage:
  uv run python scripts/m3_run.py configs/m3_suite.yaml [--workers N] [--name NAME]
  uv run python scripts/m3_run.py configs/m3_suite.yaml --smoke          # seconds
  uv run python scripts/m3_run.py --report-only data/runs/m3/<run>       # rebuild report

Full runs refuse an uncommitted git tree unless --allow-dirty (automatic with --smoke). The
run folder layout is documented in docs/m3_outputs.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from drosophila.connectome.cache import REPO_ROOT
from drosophila.experiments.suite import make_jobs, resolve_config, run_suite


def git_state() -> tuple[str, bool]:
    h = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    return h, dirty


def run(
    config_path: Path,
    smoke: bool,
    workers: int,
    name: str | None,
    allow_dirty: bool,
    out_root: Path | None = None,
) -> Path:
    import torch

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = resolve_config(raw, smoke)
    githash, dirty = git_state()
    if dirty and not (allow_dirty or smoke):
        raise SystemExit("git tree has uncommitted changes; commit first or pass --allow-dirty")
    baseline_cfg = str((REPO_ROOT / cfg["baseline_config"]).resolve())
    jobs = make_jobs(cfg)
    name = name or (("smoke_" if smoke else "") + time.strftime("%Y%m%d-%H%M%S"))
    out = (out_root or REPO_ROOT / cfg["output_root"]) / name
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    trials, spikes, vm, threads = run_suite(
        jobs, baseline_cfg, float(cfg["onset_ms"]), float(cfg["tail_ms"]), workers
    )
    wall = time.time() - t0
    trials.to_parquet(out / "trials.parquet", index=False)
    spikes.to_parquet(out / "spikes.parquet", index=False)
    vm.to_parquet(out / "vm.parquet", index=False)
    baseline = yaml.safe_load(Path(baseline_cfg).read_text(encoding="utf-8"))
    manifest = {
        "config_path": str(config_path),
        "config": cfg,
        "smoke": smoke,
        "baseline_config_path": cfg["baseline_config"],
        "baseline_config": baseline,
        "dataset": baseline.get("dataset"),
        "git_hash": githash,
        "git_dirty": dirty,
        "workers": workers,
        "threads_per_worker": threads,
        "wall_seconds": round(wall, 1),
        "n_jobs": len(jobs),
        "jobs": [asdict(j) for j in jobs],
        "simulated_trial_seconds": round(float((trials.duration_ms.fillna(0)).sum() / 1000), 1),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": __import__("os").cpu_count(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "stimulus_alignment": "per trial in trials.parquet: loom_onset_ms, loom_stop_ms, "
        "collision_ms (ms from run start; spikes.t_ms uses the same clock)",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    print(f"wrote {out} ({len(jobs)} jobs, {wall:.0f} s, {workers} workers x {threads} threads)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", nargs="?", default="configs/m3_suite.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--report-only", metavar="RUN_DIR")
    a = ap.parse_args()
    if a.report_only:
        from drosophila.experiments.report import build_report

        build_report(Path(a.report_only))
        return 0
    out = run(REPO_ROOT / a.config, a.smoke, a.workers, a.name, a.allow_dirty)
    try:
        from drosophila.experiments.report import build_report
    except ImportError:  # report module arrives in M3 step 2
        return 0
    build_report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
