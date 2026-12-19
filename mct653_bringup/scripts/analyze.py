#!/usr/bin/env python3
"""
analyze: paired Monte Carlo analysis across presets and variants.

    analyze.py table   --layer offline|results --variant field [--experiments ...] [--out CSV]
    analyze.py paired  --layer offline --variant field [--ref baseline] [--out CSV]
    analyze.py labfield --layer offline [--out CSV]       lab-vs-field, same seeds
    analyze.py anees   --layer offline --variant field [--out CSV]

Layers: 'offline' = custom 3-state EKF (Layer 1), 'results' = ROS + robot_localization (Layer 2).
Design rules:
  * Comparisons use only the seeds present in ALL compared groups (paired design);
    the seed set and n are always reported.
  * Paired differences: mean(d), t-interval at study.yaml analysis.ci_level.
  * ANEES (Bar-Shalom): N runs, dof n -> bounds chi2.ppf([.025,.975], N n)/N; reported
    with the fraction of time steps inside the bounds (empirical coverage).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402

STUDY = yaml.safe_load(open(os.path.join(HERE, "..", "config", "study.yaml")))
AN = STUDY["analysis"]
KEY = ["fused_rmse_pos", "dr_rmse_pos", "fused_rmse_yaw_deg", "dr_rmse_yaw_deg", "fused_nis_mean",
       "fused_nees_mean", "dr_nees_mean", "fused_nees_frac_in_95", "fused_rmse_pos_outage",
       "fused_max_pos_err_outage", "fused_recovery_time_s", "dr_final_err_per_100m",
       "dr_max_pos_err", "fused_max_pos_err"]


def data_dir():
    return os.environ.get("MCT653_DATA_DIR") or os.path.abspath(os.path.join(HERE, "..", "..", "..", "data"))


def load(layer, variant, ref=None, experiments=None):
    ref = ref or STUDY["reference"]
    rows = []
    for f in glob.glob(os.path.join(data_dir(), layer, variant, ref, "*", "seed_*", "metrics.json")):
        parts = f.split(os.sep)
        exp, seed = parts[-3], int(parts[-2][5:])
        if experiments and exp not in experiments:
            continue
        m = json.load(open(f))
        m.update(experiment=exp, seed=seed, variant=variant, layer=layer)
        rows.append(m)
    return pd.DataFrame(rows)


def common_seeds(df, experiments):
    sets = [set(df[df.experiment == e].seed) for e in experiments]
    return sorted(set.intersection(*sets)) if sets else []


def mean_ci(x, level=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else np.nan), np.nan, np.nan, n
    h = stats.t.ppf(0.5 + (level or AN["ci_level"]) / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h), n


def table(df, metrics=KEY):
    """Mean, std and 95 % CI per experiment over the seeds of that experiment."""
    out = []
    for exp, g in df.groupby("experiment", sort=False):
        row = {"experiment": exp, "n_seeds": g.seed.nunique()}
        for k in metrics:
            if k in g and g[k].notna().any():
                m, lo, hi, n = mean_ci(g[k])
                row.update({k + "_mean": m, k + "_std": float(g[k].std(ddof=1)), k + "_ci_lo": lo,
                            k + "_ci_hi": hi})
        out.append(row)
    return pd.DataFrame(out)


def paired(df, ref_exp, metrics=KEY):
    """Paired difference (experiment - ref_exp) per metric on the common seeds."""
    rows = []
    for exp in [e for e in df.experiment.unique() if e != ref_exp]:
        seeds = common_seeds(df, [exp, ref_exp])
        a = df[(df.experiment == exp) & df.seed.isin(seeds)].set_index("seed").sort_index()
        b = df[(df.experiment == ref_exp) & df.seed.isin(seeds)].set_index("seed").sort_index()
        for k in metrics:
            if k not in a or k not in b:
                continue
            d = (a[k] - b[k]).values
            m, lo, hi, n = mean_ci(d)
            rows.append({"experiment": exp, "vs": ref_exp, "metric": k, "n_paired": n,
                         "mean_diff": m, "ci_lo": lo, "ci_hi": hi,
                         "significant": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    return pd.DataFrame(rows)


def ensemble_anees(layer, variant, exp, est, seeds, ref=None):
    """ANEES(t) over runs with 3-dof chi2 bounds and empirical coverage."""
    ref = ref or STUDY["reference"]
    stack = []
    for s in seeds:
        ts = pd.read_csv(os.path.join(data_dir(), layer, variant, ref, exp, "seed_%04d" % s,
                                      "timeseries.csv"))
        n3, _ = evaluate.nees(ts, est)
        stack.append(n3)
    A = np.nanmean(np.vstack(stack), axis=0)
    n = len(stack)
    lo, hi = stats.chi2.ppf([0.025, 0.975], 3 * n) / n
    return {"n_runs": n, "anees_mean": float(np.mean(A)), "chi2_lo": float(lo), "chi2_hi": float(hi),
            "coverage": float(np.mean((A >= lo) & (A <= hi))), "series": A,
            "t_rel": ts["t_rel"].values}


def anees_table(layer, variant, df):
    rows = []
    for exp in df.experiment.unique():
        seeds = sorted(df[df.experiment == exp].seed)
        for est in ("dr", "fused"):
            r = ensemble_anees(layer, variant, exp, est, seeds)
            rows.append({"experiment": exp, "estimator": est, **{k: v for k, v in r.items()
                                                                  if k not in ("series", "t_rel")}})
    return pd.DataFrame(rows)


def lab_vs_field(layer, experiments=None, metrics=("dr_rmse_pos", "fused_rmse_pos", "dr_rmse_yaw_deg",
                                                  "fused_rmse_yaw_deg", "fused_nis_mean")):
    f, l = load(layer, "field", experiments=experiments), load(layer, "ideal_lab", experiments=experiments)
    rows = []
    for exp in [e for e in f.experiment.unique() if e in set(l.experiment)]:
        seeds = common_seeds(pd.concat([f, l]).assign(
            experiment=lambda d: d.experiment + "|" + d.variant), [exp + "|field", exp + "|ideal_lab"])
        a = f[(f.experiment == exp) & f.seed.isin(seeds)].set_index("seed").sort_index()
        b = l[(l.experiment == exp) & l.seed.isin(seeds)].set_index("seed").sort_index()
        row = {"experiment": exp, "n_paired": len(seeds)}
        for k in metrics:
            m, lo, hi, _ = mean_ci((a[k] - b[k]).values)
            row.update({k + "_field": float(a[k].mean()), k + "_ideal": float(b[k].mean()),
                        k + "_diff": m, k + "_diff_lo": lo, k + "_diff_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["table", "paired", "labfield", "anees"])
    ap.add_argument("--layer", default="offline")
    ap.add_argument("--variant", default="field")
    ap.add_argument("--experiments", nargs="+")
    ap.add_argument("--ref", default="baseline")
    ap.add_argument("--out")
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format)
    if a.cmd == "labfield":
        r = lab_vs_field(a.layer, a.experiments)
    else:
        df = load(a.layer, a.variant, experiments=a.experiments)
        if df.empty:
            sys.exit("no runs found for layer=%s variant=%s" % (a.layer, a.variant))
        r = {"table": lambda: table(df), "paired": lambda: paired(df, a.ref),
             "anees": lambda: anees_table(a.layer, a.variant, df)}[a.cmd]()
    print(r.to_string(index=False))
    if a.out:
        r.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
