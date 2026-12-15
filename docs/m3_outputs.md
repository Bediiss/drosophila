# M3 run folder format

Written by `scripts/m3_run.py` to `data/runs/m3/<run_name>/` (gitignored). The model is always the
frozen M2 baseline (`configs/m2_baseline.yaml`), loaded read-only through `load_baseline()`.

## Files

| File | Content |
|---|---|
| `manifest.json` | Provenance: suite config (after `--smoke`), frozen baseline config, dataset, git hash and `git_dirty`, workers, threads per worker, wall time, every job (with its seed), hardware. |
| `trials.parquet` | One row per simulated trial. |
| `spikes.parquet` | One row per spike of an output cell (GF, TTMn, PSI, DLMn). **The M4 handoff.** |
| `vm.parquet` | Trial-mean GF membrane potential for the blocked runs (E1_peak, E2_voltage). |
| `summary.json`, `report.md`, `figures/` | Metrics, report and figures (M3 step 2), rebuildable with `--report-only`. |

## Clock and alignment

All times are in ms from the start of the run (t = 0, the network at rest). Per trial,
`trials.parquet` gives:
- `loom_onset_ms`, when the disc appears at 10°;
- `loom_stop_ms`, when it reaches 90° and stops expanding;
- `collision_ms`, the projected collision time (= stop + r/v);
- `duration_ms`.

Rest runs (E4) have no loom, so those fields are NaN. `spikes.t_ms` uses the same clock, and
`spikes.t_rel_collision_ms` = `t_ms − collision_ms`.

## `spikes.parquet`

| Column | Meaning |
|---|---|
| `experiment` | `E1_control`, `E1_peak`, `E2_voltage`, `E3_silencing`, `E4_rest` |
| `condition` | `control`, `control_blocked_noise_free`, `silence_LC4`, `silence_LPLC2`, `silence_GF`, `rest` |
| `rv_ms` | loom r/v (ms); NaN for rest |
| `trial` | trial number within (experiment, condition, rv_ms), from 0 |
| `cell_type` | `GF` (DNp01), `TTMn`, `PSI`, `DLMn` (both `DLMn a, b` and `DLMn c-f`) |
| `body_id` | MaleCNS v1.0 bodyId |
| `side` | `L` or `R` (from the instance name) |
| `t_ms`, `t_rel_collision_ms` | spike time, as above |

In blocked runs (`block_gf`) the GF can't spike, so they contain no GF-driven outputs.

## `trials.parquet`

Columns: `experiment`, `condition`, `rv_ms`, `trial`, `seed`, `chunk`, the alignment fields above,
and:
- `responded`: any GF spike at or after loom onset;
- `first_gf_spike_ms`;
- `n_gf_spikes` (after onset) and `max_spikes_per_gf`;
- `false_alarm`: any GF spike before onset; for rest runs, any GF spike;
- `n_ttmn`, `n_psi`, `n_dlmn`.

## `vm.parquet`

Columns: `experiment`, `condition`, `rv_ms`, `t_ms`, `t_rel_collision_ms`, `n_trials`,
`vm_gf_r_mv`, `vm_gf_l_mv`. Trial-mean Vm relative to rest, GF spikes blocked, no GF noise.

## Determinism

Each job is one (experiment, condition, r/v, chunk of trials). Its seed is derived from that
identity and the suite's base seed (`suite.job_seed`), so outputs are identical for any number of
worker processes and any job order (tested). Full runs refuse an uncommitted git tree unless
`--allow-dirty`; `--smoke` allows it, and `git_dirty` is recorded in the manifest.
