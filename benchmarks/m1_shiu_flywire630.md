# M1 benchmark: Shiu et al. 2024 model on FlyWire 630

Recorded 2026-12-11. Network: 127,400 neurons, 14,687,178 connections.
Each experiment is 30 trials × 1,000 ms at dt = 0.1 ms (10,000 steps).

**Hardware:** 13th Gen Intel Core i7-13850HX (20 cores / 28 threads), 31 GB RAM, Windows 11.
The RTX 3500 Ada GPU was not used.

| Experiment | Brian2 2.9.0, numpy target, 6 parallel processes (s) | PyTorch 2.15.0+cpu, 1 process, 20 threads, trials batched (s) |
|---|---|---|
| `sugarR_200Hz` | 290 | 303 |
| `sugarR_100Hz` | 411 | 309 |
| `sugarR_100Hz-720575940617937543` | 315 | 310 |
| `sugarR_100Hz-720575940621754367` | 329 | 298 |
| `sugarR_100Hz-720575940622695448` | 310 | 283 |

- **Brian2:** Shiu's `model.py` at `91bdd1e`, unchanged. It fell back to the
  numpy target because Cython needs the MSVC Build Tools. One trial on its own took about 30 s. The
  `sugarR_100Hz` time (411 s) is inflated: a short PyTorch test ran at the same time.
- **PyTorch:** `scripts/reference/run_shiu_torch.py`, float64, CPU. Building the network
  took 2.9 s. The runs were done one at a time, with nothing else using the CPU.
- **Not optimised yet.** The PyTorch per-step cost (~30 ms for 30 × 127k neurons) is mostly
  dense element-wise updates of the whole state. Profile before optimising (CLAUDE.md §7).
