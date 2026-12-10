"""M1 acceptance: compare our PyTorch LIF with Shiu et al.'s Brian2 model on FlyWire 630.

Sources (spike tables in Shiu's format):
  stored   the authors' own results in their repo (results/example, made with their env)
  brian2   their model.py rerun here (scripts/reference/run_shiu_reference.py)
  torch    our simulator (scripts/reference/run_shiu_torch.py)

Criteria (approved M1 plan, ADR 0003): MN9 mean rate within ±10% of Brian2, and Pearson
r > 0.95 on per-neuron rates of neurons active in either simulation. Silencing effects are
reported against the unsilenced 100 Hz run.

Writes data/reference/comparison.json and prints a table.
Usage: uv run python scripts/reference/compare_shiu.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SHIU = REPO / "external" / "Drosophila_brain_model"
sys.path.insert(0, str(Path(__file__).parent))
from run_shiu_reference import MN9, SILENCE  # noqa: E402

N_RUN, T_RUN_S = 30, 1.0
EXPS = ["sugarR_200Hz", "sugarR_100Hz"] + [f"sugarR_100Hz-{i}" for i in SILENCE]
# The authors' stored files use their own experiment names.
STORED = {"sugarR_200Hz": "sugarR", "sugarR_100Hz": "sugarR_100Hz"} | {
    f"sugarR_100Hz-{i}": f"sugarR-{i}" for i in SILENCE
}
SOURCES = {
    "stored": lambda e: SHIU / "results" / "example" / f"{STORED[e]}.parquet",
    "brian2": lambda e: REPO / "data" / "reference" / "shiu" / f"{e}.parquet",
    "torch": lambda e: REPO / "data" / "reference" / "torch" / f"{e}.parquet",
}


def rates(path: Path) -> pd.Series:
    df = pd.read_parquet(path, columns=["flywire_id", "trial"])
    return df.groupby("flywire_id").size() / (N_RUN * T_RUN_S)


def mn9_trials(path: Path) -> np.ndarray:
    df = pd.read_parquet(path, columns=["flywire_id", "trial"])
    return df[df["flywire_id"] == MN9].groupby("trial").size().reindex(range(N_RUN)).fillna(0)


def main() -> int:
    out = {}
    rows = []
    for e in EXPS:
        r = {s: rates(f(e)) for s, f in SOURCES.items() if f(e).exists()}
        if "brian2" not in r or "torch" not in r:
            print(f"{e}: missing brian2 or torch results, skipping")
            continue
        m = {s: float(v.get(MN9, 0.0)) for s, v in r.items()}
        sd = {s: float(mn9_trials(SOURCES[s](e)).std()) for s in r}
        both = r["brian2"].index.union(r["torch"].index)
        a = r["brian2"].reindex(both).fillna(0)
        b = r["torch"].reindex(both).fillna(0)
        pearson = float(np.corrcoef(a, b)[0, 1])
        rel = (m["torch"] - m["brian2"]) / m["brian2"] if m["brian2"] else float("nan")
        res = {
            "mn9_hz": m,
            "mn9_sd_hz": sd,
            "active_neurons": {s: int(len(v)) for s, v in r.items()},
            "mn9_rel_diff_torch_vs_brian2": rel,
            "pearson_rates_torch_vs_brian2": pearson,
            "pass_mn9_10pct": abs(rel) <= 0.10,
            "pass_pearson_095": pearson > 0.95,
        }
        if "stored" in r:
            s_all = r["stored"].index.union(r["brian2"].index)
            res["pearson_rates_brian2_vs_stored"] = float(
                np.corrcoef(
                    r["stored"].reindex(s_all).fillna(0), r["brian2"].reindex(s_all).fillna(0)
                )[0, 1]
            )
        out[e] = res
        rows.append(
            {
                "experiment": e,
                **{f"MN9 {s} (Hz)": f"{m[s]:.1f} ± {sd[s]:.1f}" for s in m},
                "torch vs brian2": f"{rel:+.1%}",
                "r (rates)": f"{pearson:.3f}",
                "pass": res["pass_mn9_10pct"] and res["pass_pearson_095"],
            }
        )

    base = out.get("sugarR_100Hz")
    if base:
        for i in SILENCE:
            e = f"sugarR_100Hz-{i}"
            if e in out:
                out[e]["mn9_change_vs_100Hz"] = {
                    s: out[e]["mn9_hz"][s] - base["mn9_hz"][s] for s in out[e]["mn9_hz"]
                }

    (REPO / "data" / "reference").mkdir(parents=True, exist_ok=True)
    (REPO / "data" / "reference" / "comparison.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(pd.DataFrame(rows).to_string(index=False))
    if base:
        print("\nMN9 change when silencing (Hz, vs 100 Hz unsilenced):")
        for i in SILENCE:
            e = f"sugarR_100Hz-{i}"
            if e in out:
                ch = out[e]["mn9_change_vs_100Hz"]
                print(f"  {i}: " + ", ".join(f"{s} {v:+.1f}" for s, v in ch.items()))
    ok = all(v["pass_mn9_10pct"] and v["pass_pearson_095"] for v in out.values())
    print(f"\nALL PASS: {ok} ({len(out)} experiments)")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
