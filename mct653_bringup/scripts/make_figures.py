#!/usr/bin/env python3
"""
make_figures: figures and presentation tables from the paired 30-seed study.

    make_figures.py [--layer offline] [--out data/figures]

Writes (one file per claim):
  fig1_rmse_per_preset.png     position RMSE per preset, dead reckoning vs fused, 95 % CI over seeds
  fig2_error_vs_3sigma.png     |error| vs 3 sqrt(Pxx+Pyy) for one seed (baseline and outage)
  fig3_consistency.png         mean NIS (exact) and ANEES coverage per preset vs chi2 bounds
  fig4_outage_recovery.png     mean fused error vs time, outage windows shaded (30/60/120 s)
  fig5_lab_vs_field.png        ideal_lab vs field: position and yaw RMSE (paired seeds)
  table_presentation.csv       one row per variant x preset (paste into slides)
  table_paired_vs_baseline.csv paired differences with 95 % CI
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402
import evaluate  # noqa: E402

C = {"dr": "#d95f02", "fused": "#1b6ca8", "field": "#1b7837", "ideal_lab": "#7b3294"}


def presentation_table(layer):
    rows = []
    for variant in A.STUDY["variants"]:
        df = A.load(layer, variant)
        if df.empty:
            continue
        an = A.anees_table(layer, variant, df).set_index(["experiment", "estimator"])
        for exp in [e for e in A.STUDY["presets"] if e in set(df.experiment)]:
            g = df[df.experiment == exp]
            r = {"variant": variant, "preset": exp, "n_seeds": g.seed.nunique()}
            for k, name in (("dr_rmse_pos", "dr_rmse_m"), ("fused_rmse_pos", "fused_rmse_m"),
                            ("dr_rmse_yaw_deg", "dr_yaw_deg"), ("fused_rmse_yaw_deg", "fused_yaw_deg"),
                            ("fused_nis_mean", "nis_mean"), ("fused_nees_mean", "nees_mean"), ("dr_nees_mean", "dr_nees_mean"),
                            ("fused_rmse_pos_outage", "outage_rmse_m"),
                            ("fused_max_pos_err_outage", "outage_peak_m"),
                            ("fused_recovery_time_s", "recovery_s"),
                            ("dr_final_err_per_100m", "dr_drift_m_per_100m")):
                if k in g and g[k].notna().any():
                    m, lo, hi, _ = A.mean_ci(g[k])
                    r[name], r[name + "_ci95"] = m, (hi - lo) / 2
            r["nis_frac_in_95"] = float(g["fused_nis_frac_in_95"].mean())
            r["nees_frac_in_95"] = float(g["fused_nees_frac_in_95"].mean())
            for est in ("dr", "fused"):
                r["anees_coverage_" + est] = an.loc[(exp, est), "coverage"]
            rows.append(r)
    return pd.DataFrame(rows)


def fig1(layer, out):
    df = A.load(layer, "field")
    exps = [e for e in A.STUDY["presets"] if e in set(df.experiment)]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(exps))
    for j, (k, lab) in enumerate((("dr_rmse_pos", "dead reckoning"), ("fused_rmse_pos", "EKF + GPS"))):
        m = [A.mean_ci(df[df.experiment == e][k])[0] for e in exps]
        h = [(A.mean_ci(df[df.experiment == e][k])[2] - A.mean_ci(df[df.experiment == e][k])[1]) / 2
             for e in exps]
        ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=h, capsize=3, color=C["dr" if j == 0 else "fused"],
               label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(exps, rotation=30, ha="right")
    ax.set_ylabel("position RMSE [m]  (mean, 95 % CI, 30 seeds)")
    ax.set_title("field variant, custom 3-state EKF")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_rmse_per_preset.png"), dpi=130)
    plt.close(fig)


def fig2(layer, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, exp in zip(axes, ("baseline", "gps_outage_60s")):
        ts = pd.read_csv(os.path.join(A.data_dir(), layer, "field", A.STUDY["reference"], exp,
                                      "seed_0001", "timeseries.csv"))
        for k in ("dr", "fused"):
            ax.plot(ts.t_rel, ts[k + "_epos"], color=C[k], label=k + " |error|")
            ax.plot(ts.t_rel, 3 * np.sqrt(ts[k + "_cov_xx"] + ts[k + "_cov_yy"]), "--", color=C[k], lw=0.8,
                    label=k + " 3 sqrt(Pxx+Pyy)")
        o = ts.gps_outage.values.astype(bool)
        if o.any():
            ax.axvspan(ts.t_rel[o].min(), ts.t_rel[o].max(), color="grey", alpha=0.2)
        ax.set_title("%s, seed 1" % exp)
        ax.set_xlabel("t [s]")
    axes[0].set_ylabel("[m]")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_error_vs_3sigma.png"), dpi=130)
    plt.close(fig)


def fig3(tab, out):
    t = tab[tab.variant == "field"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(t))
    ax[0].bar(x, t.nis_mean, yerr=t.get("nis_mean_ci95"), capsize=3, color=C["fused"])
    ax[0].axhline(2, color="k", ls="--", label="expected (2 dof)")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("mean NIS (exact, per run, 30 seeds)")
    ax[1].bar(x - 0.2, t.dr_nees_mean, 0.4, color=C["dr"], label="dead reckoning")
    ax[1].bar(x + 0.2, t.nees_mean, 0.4, color=C["fused"], label="EKF + GPS")
    ax[1].axhline(3, color="k", ls="--", label="expected (3 dof)")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("mean NEES per run (30 seeds)\nANEES coverage: see table_presentation.csv")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(t.preset, rotation=35, ha="right", fontsize=8)
    ax[0].legend()
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_consistency.png"), dpi=130)
    plt.close(fig)


def fig4(layer, out):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    cols = {"gps_outage_30s": "#1b9e77", "gps_outage_60s": "#d95f02", "gps_outage_120s": "#7570b3",
            "baseline": "k"}
    for exp, c in cols.items():
        d = A.load(layer, "field", experiments=[exp])
        if d.empty:
            continue
        E = np.vstack([pd.read_csv(os.path.join(A.data_dir(), layer, "field", A.STUDY["reference"], exp,
                                                "seed_%04d" % s, "timeseries.csv")).fused_epos.values
                       for s in sorted(d.seed)])
        t = pd.read_csv(os.path.join(A.data_dir(), layer, "field", A.STUDY["reference"], exp,
                                     "seed_0001", "timeseries.csv")).t_rel.values
        ax.plot(t, np.nanmean(E, 0), color=c, label=exp)
        ax.fill_between(t, np.nanmean(E, 0) - np.nanstd(E, 0), np.nanmean(E, 0) + np.nanstd(E, 0), color=c,
                        alpha=0.12)
    ax.axvspan(60, 120, color="grey", alpha=0.12)
    ax.set_xlabel("t since start [s]")
    ax.set_ylabel("fused position error [m] (mean +/- 1 sd, 30 seeds)")
    ax.set_title("outage starts at 60 s (shaded: 60 s window)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_outage_recovery.png"), dpi=130)
    plt.close(fig)


def fig5(layer, out):
    lf = A.lab_vs_field(layer)
    lf = lf[lf.experiment.isin(["baseline", "gps_outage_60s", "gps_cov_overconfident"])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(lf))
    for a, (k, lab) in zip(ax, (("fused_rmse_pos", "fused position RMSE [m]"),
                                 ("fused_rmse_yaw_deg", "yaw RMSE [deg]"))):
        a.bar(x - 0.2, lf[k + "_ideal"], 0.4, color=C["ideal_lab"], label="ideal_lab")
        a.bar(x + 0.2, lf[k + "_field"], 0.4, color=C["field"], label="field")
        a.set_xticks(x)
        a.set_xticklabels(lf.experiment, rotation=20, ha="right")
        a.set_ylabel(lab)
    ax[0].legend()
    fig.suptitle("same 30 seeds, same trajectory")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_lab_vs_field.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layer", default="offline")
    ap.add_argument("--out", default=os.path.join(A.data_dir(), "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tab = presentation_table(a.layer)
    tab.to_csv(os.path.join(a.out, "table_presentation.csv"), index=False, float_format="%.4g")
    paired = pd.concat([A.paired(A.load(a.layer, v), "baseline").assign(variant=v)
                        for v in A.STUDY["variants"] if not A.load(a.layer, v).empty])
    paired.to_csv(os.path.join(a.out, "table_paired_vs_baseline.csv"), index=False, float_format="%.4g")
    A.lab_vs_field(a.layer).to_csv(os.path.join(a.out, "table_lab_vs_field.csv"), index=False,
                                   float_format="%.4g")
    fig1(a.layer, a.out); fig2(a.layer, a.out); fig3(tab, a.out); fig4(a.layer, a.out); fig5(a.layer, a.out)
    print("figures and tables ->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
