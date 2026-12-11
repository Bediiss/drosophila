# ADR 0004: The loom-driven inhibition route is already in the M0 subgraph

Date: 2026-12-11. Status: accepted (M2 step 2).

## Context

The approved M2 plan proposed extending the subgraph with interneurons X such that
LC4/LPLC2 → X → GF (≥5 synapses on each leg). The aim was that inhibition onto the GF could
be driven by the loom. The von Reyn et al. 2017 GF model needs inhibition that grows with
angular size, and our encoder deliberately does not inject it.

## Finding (MaleCNS v1.0, `data/processed/escape_subgraph`, 2026-12-11)

The M0 subgraph already contains every such X. All GF inputs with ≥5 synapses are hop-1
nodes, and the subgraph keeps all chemical connections among its nodes (ADR 0002).

- **124 interneurons** receive ≥5 synapses from LC4/LPLC2 and send ≥5 to the GF.
- **Excitatory routes** (sign +1): 7,855 synapses onto the GF, e.g. PVLP122, SAD064, PVLP151,
  PVLP123, AVLP452, DNp103.
- **Inhibitory routes** (sign −1): 3,168 synapses onto the GF, from PVLP010 (GABA), GNG300,
  LHAD1g1 and CB3513.

## Decision

No subgraph change. Instead, the simulations report the loom-driven inhibition the network
produces.

## Consequences

- **Silent inhibition.** The GF's other inhibitory inputs in the subgraph (9,461 of its 12,629
  inhibitory synapses) come from neurons that LC4/LPLC2 do not drive within the subgraph. In
  simulation they stay silent. If the network under-produces inhibition at large angles
  compared with von Reyn 2017, this is a likely cause. Fixing it would mean expanding further
  upstream, which is a scope decision for the owner.
- **No delays fitted.** Inhibition through one interneuron arrives one synaptic delay
  (1.8 ms) after excitation. von Reyn's fitted inhibitory delays are longer (24.8 ms and
  37.5 ms). We do not tune delays to match.
