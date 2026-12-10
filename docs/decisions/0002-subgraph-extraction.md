# ADR 0002: How the escape subgraph is extracted

Date: 2026-12-10. Status: accepted (implemented in M0 task 6; the owner reviews the diff).

## Context

M0 needs a subgraph around the Giant Fiber (DNp01) that a simulator can run on. The plan
says "follow connections upstream and downstream to a configurable depth, keeping only
connections above a minimum synapse count (5)". Measured on `male-cns:v1.0`:

- Inputs at hop 1 with ≥5 synapses: 810 neurons. Outputs at hop 1: 116.
- Outputs at hop 2, unfiltered: about 6,600 more neurons and 16k connections. Most of these
  are generic nerve-cord interneurons, not the escape circuit.
- GF → PSI has only 3, 2, 9 and 2 chemical synapses across the four GF/PSI pairs, because
  the connection is mainly electrical (Blagburn et al. 1999). The threshold alone drops PSI,
  and with it the only route to the flight-muscle motor neurons (PSI → DLMn).

## Decisions

1. **Superclass filter beyond hop 1.** Each direction has an optional list of superclasses.
   Hops after the first keep only neurons in that list. The escape config uses
   `[vnc_motor, vnc_efferent]` downstream, so hop 2 is motor and efferent neurons only (233).
   Hop 1 is never filtered.
2. **Literature edges are part of the graph, not decoration.** Each configured
   electrical edge is expanded to neuron pairs. The expansion follows those pairs like
   chemical connections, and their endpoints are always included. That brings in PSI
   and, at hop 2, the DLM motor neurons.
3. **Pairing rule.** `same_side` pairs neurons whose instance names end in the same `_L` or
   `_R`. For GF→TTMn the data supports it (GF_R→TTMn_R 70 synapses, GF_L→TTMn_L 20). For
   GF→PSI it is an **assumption**, because the chemical counts are ambiguous. `all` is
   available as an alternative.
4. **Induced subgraph.** After choosing the neurons, every chemical connection among them
   with ≥5 synapses is kept, including connections within a layer (e.g. LC4 → LC4). The
   simulator needs the recurrence, not only the BFS tree.
5. **Electrical edges carry no weight or sign** (`weight` and `sign` are NA). Their strength
   is a model parameter to set in M1, from the literature.
6. **Data access goes through a small interface** (`ConnectomeSource`). `NeuprintSource`
   queries live; `FrameSource` takes in-memory tables. Tests run offline on a toy graph, and
   the bulk flat files can be plugged in later without touching the extraction logic.

## Consequences

- The subgraph is about 1,100 neurons and 23.6k chemical connections, small enough for M1.
- The superclass filter is a modelling choice: hop-2 interneurons that might matter for
  coordination (e.g. the long-mode escape) are left out. Widen the filter when M2 needs them.
- Changing pairing or filters only means editing `configs/escape_subgraph.yaml`.
  `meta.json` records the config, dataset, server version, query time and git commit of
  every extraction.
