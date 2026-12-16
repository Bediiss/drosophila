"""Gate 0 telemetry: timings per gameplay phase (calm, lunge, bird, bullet), summarised as
n / p50 / p95 / max. Cheap enough to stay on (bounded deques); dumped on request to
data/runs/sandbox_telemetry/."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

PHASES = ("calm", "lunge", "bird", "bullet")
OUT = Path(__file__).resolve().parents[3] / "data" / "runs" / "sandbox_telemetry"


def phase_of(world, runner) -> str:
    """(d) slow motion beats (b) spider lunge beats (c) bird present beats (a) calm.
    "bullet" = live at <= 0.1x, auto bullet-time (0.05x after a GF spike) or chosen by hand:
    the picture is produced the same way either way."""
    if (
        not runner.replay
        and not runner.paused
        and (runner.eff_speed < runner.speed - 1e-6 or runner.eff_speed <= 0.1)
    ):
        return "bullet"
    if world.spider.mode in ("crouch", "lunge"):
        return "lunge"
    if getattr(world, "bird", None) is not None and world.bird.mode in (
        "circle",
        "dive",
        "climb",
        "carry",
    ):
        return "bird"
    return "calm"


class Telemetry:
    def __init__(self, maxlen: int = 50000):
        self.samples: dict[str, dict[str, deque]] = defaultdict(
            lambda: defaultdict(lambda: deque(maxlen=maxlen))
        )
        self.sim_ms: dict[str, float] = defaultdict(float)  # world time advanced, per phase
        self.wall_s: dict[str, float] = defaultdict(float)  # wall time spent, per phase
        self.t0 = time.time()

    def add(self, phase: str, key: str, value: float) -> None:
        self.samples[phase][key].append(float(value))

    def summary(self) -> dict:
        out = {}
        for ph in PHASES:
            d = {}
            for key, vals in sorted(self.samples[ph].items()):
                a = np.asarray(vals)
                if len(a):
                    d[key] = {
                        "n": int(len(a)),
                        "p50": float(np.percentile(a, 50)),
                        "p95": float(np.percentile(a, 95)),
                        "max": float(a.max()),
                        "mean": float(a.mean()),
                    }
            if self.wall_s[ph] > 0:
                d["achieved_speed"] = self.sim_ms[ph] / 1000.0 / self.wall_s[ph]
                d["wall_s"] = self.wall_s[ph]
            out[ph] = d
        return out

    def reset(self) -> None:
        self.samples.clear()
        self.sim_ms.clear()
        self.wall_s.clear()
        self.t0 = time.time()

    @staticmethod
    def save(name: str, payload: dict) -> Path:
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        p.write_text(json.dumps(payload, indent=1, default=float))
        return p
