"""M2 GF threshold/noise check, step 2: offline 2D sweep over (dV_th_GF, sigma_GF).

Usage: uv run python scripts/m2_gf_threshold_sweep.py configs/m2_gf_threshold.yaml

Uses the spike-blocked GF recordings of step 1. Exact before the first spike: the GF's total
membrane potential is v_det + u, where v_det is the recorded noise-free Vm (re rest) and u is
the membrane response to the GF's own OU current, generated with the same discrete update as
LIFNetwork.run with a Background (I_bg starts stationary, v at rest; each step
u <- u a_m + I (1 - a_m), then I <- mu + (I - mu) a_I + s_I xi; dt 0.1 ms, tau_I 5, tau_m 20
ms; sigma_I = sigma_V sqrt((tau_I + tau_m) / tau_I)). A first spike happens when v_det + u
exceeds dV_th. u is linear in sigma, so unit-sigma noise is drawn once per trial and scaled.

Scoring (as the earlier P(GF) pipeline): a response is a GF spike from loom onset to the end of
the run (300 ms after the 90 deg stop); "either GF" (both GFs are driven: every LC4/LPLC2 cell
gets the same rate) is the main score, single-GF is also reported. False alarms: share of trials
with a GF spike in the 400 ms before the loom, and a rate (Hz) from the settled 200-400 ms.
Outputs in <output_dir>: sweep_<variant>.csv, gf_threshold_maps.png, candidates.csv.
"""

from __future__ import annotations

import contextlib
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from drosophila.connectome.cache import REPO_ROOT  # noqa: E402
from drosophila.experiments.metrics import size_threshold_fit  # noqa: E402

SHORT_MODE = {8: 0.368, 14: 0.241, 40: 0.210, 70: 0.178, 140: 0.085}  # vR 2014 Fig. 1f
TAU_M = 20.0
TARGET_SLOPE = float(
    np.polyfit(np.log10(list(SHORT_MODE)), [100 * v for v in SHORT_MODE.values()], 1)[0]
)


def unit_noise(shape, dt, tau_i, rng):
    """Membrane response u (steps, ...) to an OU current with free-membrane SD 1 mV, with the
    exact discrete update of LIFNetwork.run."""
    a_m, a_i = math.exp(-dt / TAU_M), math.exp(-dt / tau_i)
    sig_i = math.sqrt((tau_i + TAU_M) / tau_i)
    s_i = sig_i * math.sqrt(1 - a_i**2)
    xi = rng.standard_normal(shape).astype(np.float64)
    xi[0] = sig_i * xi[0] / s_i  # J_0 = stationary I_0 (scaled so lfilter's gain s_i gives it)
    j = lfilter([s_i], [1.0, -a_i], xi, axis=0)  # current used at each step
    return lfilter([1 - a_m], [1.0, -a_m], j, axis=0).astype(np.float32)


def grid(spec):
    return np.round(np.arange(spec["start"], spec["stop"] + 1e-9, spec["step"]), 4)


def main() -> int:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = REPO_ROOT / cfg["output_dir"]
    sw = cfg["sweep"]
    tag = sw.get("tag", "")  # output suffix, e.g. for a refinement grid
    thetas, sigmas = grid(sw["dv_th_mv"]), grid(sw["sigma_gf_mv"])
    draws = int(sw["noise_draws"])
    rng = np.random.default_rng(12345)
    fa0, fa1 = sw["fa_window_ms"]
    fr0, fr1 = sw["fa_rate_window_ms"]
    results, cand_rows = {}, []
    for var in cfg["variants"]:
        name = var["name"]
        p_resp, p_resp_single = {}, {}
        fa_share = fa_rate = None
        maxes = {}
        for rv in SHORT_MODE:
            d = np.load(out / f"{name}_rv{rv}.npz")
            vm, dt = d["vm"], float(d["dt"])
            onset = float(d["onset_ms"])
            t = np.arange(vm.shape[0]) * dt
            pre = (t >= fa0) & (t < fa1)
            settled = (t >= fr0) & (t < fr1)
            loom = t >= onset
            n_s, n_tr, n_gf = vm.shape
            m_loom = np.zeros((len(sigmas), draws, n_tr, n_gf), np.float32)
            m_pre = np.zeros_like(m_loom)
            m_set = np.zeros_like(m_loom)
            for k in range(draws):
                u = unit_noise((n_s, n_tr, n_gf), dt, float(sw["tau_i_ms"]), rng)
                for si, s in enumerate(sigmas):
                    x = vm + np.float32(s) * u
                    m_loom[si, k] = x[loom].max(axis=0)
                    m_pre[si, k] = x[pre].max(axis=0)
                    m_set[si, k] = x[settled].max(axis=0)
            maxes[rv] = m_loom
            th = thetas[None, :, None]
            either = m_loom.max(axis=3).reshape(len(sigmas), 1, -1)
            p_resp[rv] = (either > th).mean(axis=2)  # (sigma, theta)
            single = m_loom.reshape(len(sigmas), 1, -1)
            p_resp_single[rv] = (single > th).mean(axis=2)
            if rv == 8:  # pre-loom statistics are the same for every speed; use one recording
                fa_share = (m_pre.max(axis=3).reshape(len(sigmas), 1, -1) > th).mean(axis=2)
                set_share = (m_set.max(axis=3).reshape(len(sigmas), 1, -1) > th).mean(axis=2)
                fa_rate = set_share / ((fr1 - fr0) / 1000)  # Hz, either GF
            print(f"{name} r/v {rv} done", flush=True)
        ps = np.stack([p_resp[rv] for rv in SHORT_MODE])  # (rv, sigma, theta)
        target = np.array(list(SHORT_MODE.values()))[:, None, None]
        rmse = np.sqrt(((ps - target) ** 2).mean(axis=0))
        x = np.log10(list(SHORT_MODE))
        xc = x - x.mean()
        slope = 100 * np.tensordot(xc, ps - ps.mean(axis=0), axes=(0, 0)) / (xc**2).sum()
        ratio = ps[-1] / np.where(ps[0] > 0, ps[0], np.nan)
        rows = []
        for si, s in enumerate(sigmas):
            for ti, th in enumerate(thetas):
                row = {
                    "sigma_gf_mv": s,
                    "dv_th_mv": th,
                    "fa_share_400ms": fa_share[si, ti],
                    "fa_rate_hz": fa_rate[si, ti],
                    "rmse_s": rmse[si, ti],
                    "slope_pct_per_decade": slope[si, ti],
                    "p140_over_p8": ratio[si, ti],
                }
                for j, rv in enumerate(SHORT_MODE):
                    row[f"p_{rv}"] = ps[j, si, ti]
                    row[f"p_single_{rv}"] = p_resp_single[rv][si, ti]
                rows.append(row)
        df = pd.DataFrame(rows)
        tol, rmax = sw["viable"]["slope_tol_pct_per_decade"], sw["viable"]["rmse_s_max"]
        df["passes_fa_gate"] = df.fa_share_400ms <= sw["gate_fa_share"]
        df["viable"] = (
            df.passes_fa_gate
            & ((df.slope_pct_per_decade - TARGET_SLOPE).abs() <= tol)
            & (df.rmse_s <= rmax)
        )
        df.to_csv(out / f"sweep_{name}{tag}.csv", index=False)
        results[name] = (df, rmse, slope, fa_share)
        # candidates: viable first; else best RMSE among gate-passing points
        pool = df[df.viable] if df.viable.any() else df[df.passes_fa_gate]
        for _, r in pool.sort_values("rmse_s").head(3).iterrows():
            si = int(np.argmin(np.abs(sigmas - r.sigma_gf_mv)))
            fit = None
            rvs, tts = [], []
            for rv in SHORT_MODE:
                d = np.load(out / f"{name}_rv{rv}.npz")
                vm, dt = d["vm"], float(d["dt"])
                onset, coll = float(d["onset_ms"]), float(d["collision_ms"])
                u = unit_noise(vm.shape, dt, float(sw["tau_i_ms"]), np.random.default_rng(7 + rv))
                xx = (vm + np.float32(r.sigma_gf_mv) * u).max(axis=2)  # either GF
                tt = np.arange(vm.shape[0]) * dt
                cross = (xx > r.dv_th_mv) & (tt >= onset)[:, None]
                hit = cross.any(axis=0)
                first = np.argmax(cross, axis=0) * dt - coll
                rvs += [rv] * int(hit.sum())
                tts += list(first[hit])
            with contextlib.suppress(ValueError):  # fewer than two speeds with responses
                fit = size_threshold_fit(np.array(rvs), np.array(tts))
            cand_rows.append(
                {
                    "variant": name,
                    **r.to_dict(),
                    "size_threshold_deg": None if fit is None else fit.threshold_deg,
                    "size_threshold_delay_ms": None if fit is None else fit.delay_ms,
                    "size_threshold_r2": None if fit is None else fit.r2,
                }
            )
        print(
            f"{name}: gate-passing points {int(df.passes_fa_gate.sum())}, viable "
            f"{int(df.viable.sum())} of {len(df)}",
            flush=True,
        )
    cand = pd.DataFrame(cand_rows)
    cand.to_csv(out / f"candidates{tag}.csv", index=False)
    pd.set_option("display.width", 300)
    print(f"target slope {TARGET_SLOPE:.1f} %/decade")
    print(cand.round(3).to_string(index=False))

    fig, axes = plt.subplots(len(results), 3, figsize=(14, 4 * len(results)), squeeze=False)
    ext = [thetas[0], thetas[-1], sigmas[0], sigmas[-1]]
    for r_i, (name, (df, rmse, slope, fa)) in enumerate(results.items()):
        gate = fa <= sw["gate_fa_share"]
        panels = [
            (
                np.log10(np.clip(fa, 1e-4, 1)),
                "Blues",
                "false alarms, 400 ms pre-loom (log10 share)",
                None,
            ),
            (
                np.where(gate, rmse, np.nan),
                "Purples_r",
                "RMSE vs von Reyn 2014 (gate-passing)",
                None,
            ),
            (
                np.where(gate, slope - TARGET_SLOPE, np.nan),
                "RdBu_r",
                f"slope minus target ({TARGET_SLOPE:.1f} %/decade), gate-passing",
                30,
            ),
        ]
        for c, (z, cmap, title, lim) in enumerate(panels):
            ax = axes[r_i, c]
            kw = {"vmin": -lim, "vmax": lim} if lim else {}
            im = ax.imshow(z, origin="lower", aspect="auto", extent=ext, cmap=cmap, **kw)
            ax.contour(
                thetas, sigmas, fa, levels=[sw["gate_fa_share"]], colors="#333333", linewidths=1.0
            )
            via = df.pivot(index="sigma_gf_mv", columns="dv_th_mv", values="viable").to_numpy()
            if via.any():
                ax.contour(
                    thetas,
                    sigmas,
                    via.astype(float),
                    levels=[0.5],
                    colors="#e07b00",
                    linewidths=1.5,
                )
            ax.set_title(f"{name}: {title}", fontsize=8)
            ax.set_xlabel("GF threshold above rest, dV_th (mV)")
            ax.set_ylabel("GF noise sigma_GF (mV)")
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(
        "GF threshold x noise (offline, exact before first spike). Black: 1% false-alarm "
        "gate. Orange: viable region (gate, slope within tolerance, RMSE <= 0.05).",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / f"gf_threshold_maps{tag}.png", dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
