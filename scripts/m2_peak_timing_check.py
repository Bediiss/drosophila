"""M2 sanity check: why does our GF voltage peak early at r/v 10 (-17 vs von Reyn's -10 ms)?

Usage: uv run python scripts/m2_peak_timing_check.py   (seconds; no network simulation)

The GF's response to an LC population firing at rate r(t) is, to first order, r filtered by
the synaptic and membrane kernels (tau_syn 5, tau_m 20 ms) after the 1.8 ms synaptic delay.
So each encoder setting predicts the peak time of the LC4 and LPLC2 parts of the GF voltage
directly. Compared settings: no inverse filter (raw von Reyn shapes as rates), the old analytic
inverse, and NNLS with smoothness 0, 0.01, 0.1 (current) and 1. Also reported: the peak of
von Reyn's own components and of the fitted m2_fit2gain mix (no-background gains 15/10 Hz;
LC4 and LPLC2 weights onto the GF from the timing diagnostic).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from drosophila.sim.encoder import (
    DELAY_LC4_EXC,
    DELAY_SIZE_EXC,
    LoomEncoder,
    size_exc,
    velocity_exc,
    vonreyn2017_gf_vm,
)
from drosophila.sim.stimulus import Loom, delay

DT, TAU_M, TAU_S, SYN_DELAY = 0.1, 20.0, 5.0, 1.8
LC4_W, LPLC2_W = 28.8, 22.2  # mV per presynaptic spike summed per GF (normalised v1)


def gf_filter(r):
    a_s, a_m = np.exp(-DT / TAU_S), np.exp(-DT / TAU_M)
    g = lfilter([DT / TAU_S], [1, -a_s], delay(r, SYN_DELAY, DT))
    return lfilter([1 - a_m], [1, -a_m], g)


def main() -> int:
    for rv in (10, 40, 80):
        lm = Loom(rv_ms=rv, start_deg=10, stop_deg=90, onset_ms=200)
        t = np.arange(0, lm.onset_ms + lm.expansion_ms + 300, DT)
        tc = t - lm.collision_ms
        stop = -rv
        vr = vonreyn2017_gf_vm(lm, t, DT)
        th, thd = lm.theta(t), lm.theta_dot(t)
        v_ref = velocity_exc(delay(thd, DELAY_LC4_EXC, DT)) - velocity_exc(0.0)
        s_ref = size_exc(delay(th, DELAY_SIZE_EXC, DT)) * (delay(thd, DELAY_SIZE_EXC, DT) > 0)
        print(f"\nr/v {rv} ms (loom stops at {stop} ms re collision). Peak times re collision:")
        print(
            f"  von Reyn total Vm {tc[np.argmax(vr['vm'])]:7.1f} | his LC4 excitation "
            f"{tc[np.argmax(v_ref)]:7.1f} | his size excitation {tc[np.argmax(s_ref)]:7.1f}"
        )
        settings = [
            ("raw shapes (no inverse)", False, None),
            ("analytic inverse", "analytic", None),
        ]
        settings += [(f"NNLS smoothness {lam:g}", "nnls", lam) for lam in (0.0, 0.01, 0.1, 1.0)]
        for name, inv, lam in settings:
            kw = {} if lam is None else {"nnls_smoothness": lam}
            enc = LoomEncoder(15.0, 10.0, inverse_filter=inv, **kw)
            r = enc.rates(lm, t, DT)
            u4, u2 = gf_filter(r["LC4"]), gf_filter(r["LPLC2"])
            mix = LC4_W * u4 / 1000 + LPLC2_W * u2 / 1000  # spikes/s x mV x s -> mV scale
            print(
                f"  {name:26s} LC4 part {tc[np.argmax(u4)]:7.1f} | LPLC2 part "
                f"{tc[np.argmax(u2)]:7.1f} | fitted mix {tc[np.argmax(mix)]:7.1f} "
                f"| LC4 rate stops {tc[np.nonzero(r['LC4'] > 1e-3 * r['LC4'].max())[0][-1]]:6.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
