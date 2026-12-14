# ADR 0005: Normalise synaptic weights by each target's full-CNS in-degree

Date: 2026-12-14. Status: accepted (owner approved the plan; firing-rate gate pending).

## Context

The v1 timing diagnostic (`scripts/m2_inh_timing.py`, STATUS "Inhibition timing diagnostic on
v1") found the m2c model in a sparse-spike regime. Each LC4 cell fired 0.006 spikes per loom,
and each spike was worth about 14 mV at the GF. The interneurons almost never fired, so no
disynaptic path, inhibitory or not, could act. The cause is one global weight per synapse
(synapse count × w_syn) together with the w_syn/gain degeneracy: the fit traded a large w_syn
for near-zero LC rates.

The owner set the rule for choosing a fix: if the GF were the only cell with an outsized
in-degree, scale the GF alone (Option A). If other cells also span orders of magnitude, normalise
every target by its full-CNS in-degree, with a floor (Option B).

## Evidence (`scripts/m2_indegree.py`, MaleCNS v1.0)

| Group | Cells | P10 | Median | P90 | Max | Median % kept in v1 |
|---|---|---|---|---|---|---|
| GF (DNp01) | 2 | 19,213 | 21,739 | 24,265 | 24,896 | 82% |
| LC4 | 126 | 1,917 | 2,434 | 3,139 | 4,122 | 5.5% |
| LPLC2 | 176 | 1,451 | 1,907 | 2,702 | 3,247 | 7.9% |
| Top-17 inhibitory types | 48 | 1,033 | 4,372 | 13,157 | 29,542 | 11% |
| Rest of v1 | 747 | 593 | 2,761 | 10,622 | 44,912 | 5.2% |

The GF is 9.3× the v1 median, but 12 other v1 cells have more input. The inhibitory types span
more than a decade (P10 to P90). That is Option B.

Reference values (`scripts/indegree_table.py`):

| Population | Cells | P10 | Median | P90 |
|---|---|---|---|---|
| All annotated neurons | 166,576 | 112 | 364 | 1,669 |
| Central brain (`cb_intrinsic`) | 32,164 | 311 | 730 | 2,907 |
| Optic lobe (`ol_intrinsic`) | 89,401 | 131 | 288 | 727 |
| Visual projection | 9,200 | 335 | 758 | 2,170 |
| VNC intrinsic | 13,160 | 255 | 798 | 3,016 |

The whole-CNS median is 2.0× below the central-brain median, pulled down by small optic-lobe
neurons, which sits at the owner's 2× threshold.

## Decision

w_ij = sign_ij × count_ij × w_syn × N_ref / (N_in,j + N0)

- **w_syn = 0.275 mV, Shiu et al. 2024's value, pinned (not fitted).** This anchors the
  operating regime and removes the w_syn/gain degeneracy. Only the LC4 and LPLC2 gains stay free.
- **N_in,j** is the target's **full-CNS** in-degree, never the subgraph's. Exact definition:
  - the `post` column of `body-stats-male-cns-v1.0-minconf-0.5.feather`, the number of
    postsynaptic sites on the body at synapse confidence ≥ 0.5;
  - every incoming **chemical** synapse counts, from any presynaptic body, including
    unannotated fragments and orphans;
  - there is no per-connection threshold;
  - checked equal, for all 1,099 v1 nodes, to the summed incoming weights in
    `connectome-weights-male-cns-v1.0-minconf-0.5.feather` over all presynaptic bodies.
- **Difference from v1's edges:** v1 keeps only connections of ≥ 5 synapses between its own
  nodes (ADR 0002). N_in therefore also counts weak connections and all input from outside v1:
  82% of the GF's input is in v1, but only 5–11% of most other cells'.
- **N_ref = 730**, the central-brain (`cb_intrinsic`) median of N_in. **N0 = 311**, its 10th
  percentile. A typical central-brain neuron keeps about w_syn × 0.70 per synapse. Same N_in
  definition throughout.
- **Sensitivity** (step 3 gate): N_ref = 364 (whole-CNS median), N0 × 0.5 (156) and
  N0 × 2 (622).
- **Unchanged:** electrical spike transmission (literature edges, a fixed jump in mV), the
  Poisson kick onto stimulated LC cells, and every sign.
- **Off by default** (`norm=None`), so M1 and m2c reproduce exactly.

## Consequences

- One LC4 spike moves the GF by roughly 0.2 mV instead of about 14 mV, so LC rates can be
  physiological. "Tens of Hz, several spikes per cell per loom" is an owner-stated assumption
  (G10), checked in the step 3 gate.
- **Risk:** the interneurons keep only 5–11% of their real input in v1. Normalising by the full
  in-degree is honest about that missing input, but it may leave them under-driven. The step 3
  gate checks this; if it happens, the next decision is about background input.
- The three untyped orphan fragments in v1 have N_in 33–57; the floor N0 keeps their weights
  bounded.
