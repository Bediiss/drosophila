"""Motor commands for the body: per-trial output-neuron spike times (M4).

A `MotorCommands` holds, for one trial, the spike times (ms, run clock) of the GF, TTMn, PSI and
DLMn by side, plus the loom's onset, stop and collision times. `from_spikes_parquet` reads them
from an M3 run folder (docs/m3_outputs.md), open loop. The closed-loop source (M4 step 3) will
produce the same object from a live brain run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MotorCommands:
    experiment: str
    condition: str
    rv_ms: float
    trial: int
    loom_onset_ms: float
    loom_stop_ms: float
    collision_ms: float
    spikes: dict[str, dict[str, tuple[float, ...]]] = field(default_factory=dict)
    # spikes[cell_type][side] = sorted spike times (ms), cell_type in GF, TTMn, PSI, DLMn

    def times(self, cell_type: str, side: str | None = None) -> np.ndarray:
        d = self.spikes.get(cell_type, {})
        if side is not None:
            return np.asarray(d.get(side, ()), dtype=float)
        return np.sort(np.concatenate([np.asarray(v, dtype=float) for v in d.values()] or [[]]))

    def first(self, cell_type: str, side: str | None = None) -> float | None:
        t = self.times(cell_type, side)
        return float(t.min()) if len(t) else None

    @property
    def ttmn_sides(self) -> str:
        """'' (none), 'L', 'R' or 'LR'."""
        return "".join(s for s in ("L", "R") if len(self.times("TTMn", s)))


def from_spikes_parquet(
    run_dir: str | Path, experiment: str | None = None, condition: str | None = None
) -> list[MotorCommands]:
    """All trials of an M3 run (optionally one experiment/condition), open loop."""
    run_dir = Path(run_dir)
    trials = pd.read_parquet(run_dir / "trials.parquet")
    spikes = pd.read_parquet(run_dir / "spikes.parquet")
    if experiment:
        trials, spikes = (
            trials[trials.experiment == experiment],
            spikes[spikes.experiment == experiment],
        )
    if condition:
        trials, spikes = (
            trials[trials.condition == condition],
            spikes[spikes.condition == condition],
        )
    key = ["experiment", "condition", "rv_ms", "trial"]
    groups = {k: g for k, g in spikes.groupby(key)}
    out = []
    for r in trials.itertuples(index=False):
        g = groups.get((r.experiment, r.condition, r.rv_ms, r.trial))
        sp: dict[str, dict[str, tuple[float, ...]]] = {}
        if g is not None:
            for (ct, side), h in g.groupby(["cell_type", "side"]):
                sp.setdefault(ct, {})[side] = tuple(sorted(h.t_ms.tolist()))
        out.append(
            MotorCommands(
                r.experiment,
                r.condition,
                float(r.rv_ms),
                int(r.trial),
                float(r.loom_onset_ms),
                float(r.loom_stop_ms),
                float(r.collision_ms),
                sp,
            )
        )
    return out
