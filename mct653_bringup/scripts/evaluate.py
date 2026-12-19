#!/usr/bin/env python3
"""
evaluate: accuracy and consistency metrics for exported MCT653 runs.

    rosrun mct653_bringup evaluate.py RUN_DIR [RUN_DIR ...] [--summary DIR] [--plots]

Each RUN_DIR is a bag_to_csv output directory. Per run, writes metrics.json
(and plots.png with --plots). With --summary, also writes
  DIR/summary_runs.csv          one row per run (all scalar metrics)
  DIR/summary_experiments.csv   mean / std / n per experiment
  DIR/anees_<experiment>.csv    Monte Carlo ANEES per time step with chi2 bounds
  DIR/anees_<experiment>.png    (with --plots)

Metrics, for dr (ekf_local, odom+IMU) and fused (ekf_global, odom+IMU+GPS),
over the experiment window [start, done]:
  rmse_pos, rmse_x, rmse_y, rmse_yaw_deg, mean/max/final position error
  rmse_pos_outage, max_pos_err_outage      (only samples inside GPS outages)
  nees_mean (3-dof: x, y, yaw), nees_pos_mean (2-dof: x, y)
  nees_frac_in_95: fraction of samples inside the two-sided 95 % chi2 interval
  nis_* (fused only, GPS updates): nu = z - x_prior, S = P_prior + R, 2-dof.

NIS: the custom EKF3 (offline layer) writes topics/nis_exact.csv with the
innovation nu and S taken INSIDE the filter -> exact NIS (fused_nis_exact = 1).
robot_localization does not publish innovations, so for ROS runs the prior is
APPROXIMATED by the last ekf_global output strictly before each GPS stamp
(<= 1/frequency = 33 ms earlier, prediction from it neglected) and R is the
covariance navsat_transform attached to /gps/odometry (fused_nis_exact = 0).
Extra metrics: <k>_path_len_m, <k>_final_err_per_100m, fused_recovery_time_s
(time after the last outage until the error stays below
max(recovery_factor x median pre-outage error, recovery_floor) for recovery_hold s).

ANEES consistency test (Bar-Shalom): for N runs and dof n, a consistent filter
satisfies N*ANEES ~ chi2(N*n); bounds are chi2.ppf([.025,.975], N n) / N.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2

EST = ("dr", "fused")


def _study():
    """Analysis parameters (config/study.yaml); defaults if the file is not found."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "study.yaml")
    try:
        return yaml.safe_load(open(p))["analysis"]
    except (OSError, KeyError):
        return {"recovery_factor": 1.5, "recovery_floor": 0.30, "recovery_hold": 5.0,
                "preoutage_window": [20.0, 60.0]}


# --------------------------------------------------------------------------- #
def nees(ts, k):
    """Return (nees_3dof, nees_2dof) arrays for estimator prefix k."""
    e = np.stack([ts[k + "_ex"], ts[k + "_ey"], ts[k + "_eyaw"]], axis=1)
    P = np.empty((len(ts), 3, 3))
    P[:, 0, 0], P[:, 1, 1], P[:, 2, 2] = ts[k + "_cov_xx"], ts[k + "_cov_yy"], ts[k + "_cov_yawyaw"]
    P[:, 0, 1] = P[:, 1, 0] = ts[k + "_cov_xy"]
    P[:, 0, 2] = P[:, 2, 0] = ts[k + "_cov_xyaw"]
    P[:, 1, 2] = P[:, 2, 1] = ts[k + "_cov_yyaw"]
    n3 = np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])
    n2 = np.einsum("ni,ni->n", e[:, :2], np.linalg.solve(P[:, :2, :2], e[:, :2, None])[..., 0])
    return n3, n2


def frac_in(x, dof, n_runs=1):
    lo, hi = chi2.ppf([0.025, 0.975], dof * n_runs) / n_runs
    x = x[np.isfinite(x)]
    return float(np.mean((x >= lo) & (x <= hi))) if len(x) else float("nan")


def nis_exact(run_dir, t0, t1):
    f = os.path.join(run_dir, "topics", "nis_exact.csv")
    if not os.path.isfile(f):
        return None
    d = pd.read_csv(f)
    v = d["nis"][(d["t"] >= t0) & (d["t"] <= t1)].values
    if not len(v):
        return None
    return {"nis_mean": float(np.mean(v)), "nis_frac_in_95": frac_in(v, 2),
            "nis_count": int(len(v)), "nis_dof": 2, "nis_exact": 1}


def recovery_time(ts, k, par):
    """Seconds after the LAST outage ends until error < threshold for `hold` s (NaN: never)."""
    o = ts["gps_outage"].values.astype(bool)
    if not o.any():
        return None
    t, e = ts["t_rel"].values, ts[k + "_epos"].values
    end = np.flatnonzero(o)[-1] + 1
    if end >= len(t):
        return float("nan")
    lo, hi = par["preoutage_window"]
    pre = e[(t >= lo) & (t < min(hi, t[np.flatnonzero(o)[0]]))]
    thr = max(par["recovery_factor"] * (np.median(pre) if len(pre) else 0.0), par["recovery_floor"])
    dt = float(np.median(np.diff(t)))
    need = max(1, int(round(par["recovery_hold"] / dt)))
    ok = (e[end:] <= thr).astype(int)
    run = np.convolve(ok, np.ones(need, dtype=int), mode="valid")
    hit = np.flatnonzero(run >= need)
    return float(t[end + hit[0]] - t[end]) if len(hit) else float("nan")


def nis(run_dir, t0, t1):
    r = nis_exact(run_dir, t0, t1)
    if r is not None:
        return r
    try:
        z = pd.read_csv(os.path.join(run_dir, "topics", "gps_odometry.csv"))
        est = pd.read_csv(os.path.join(run_dir, "topics", "ekf_global.csv"))
    except FileNotFoundError:
        return None
    z = z[(z["t"] >= t0) & (z["t"] <= t1)]
    te = est["t"].values
    idx = np.searchsorted(te, z["t"].values, side="left") - 1
    ok = idx >= 0
    z, idx = z[ok], idx[ok]
    if len(z) == 0:
        return None
    pr = est.iloc[idx]
    nu = np.stack([z["x"].values - pr["x"].values, z["y"].values - pr["y"].values], axis=1)
    S = np.empty((len(z), 2, 2))
    S[:, 0, 0] = pr["cov_xx"].values + z["cov_xx"].values
    S[:, 1, 1] = pr["cov_yy"].values + z["cov_yy"].values
    S[:, 0, 1] = S[:, 1, 0] = pr["cov_xy"].values + z["cov_xy"].values
    v = np.einsum("ni,ni->n", nu, np.linalg.solve(S, nu[..., None])[..., 0])
    return {"nis_mean": float(np.mean(v)), "nis_frac_in_95": frac_in(v, 2),
            "nis_count": int(len(v)), "nis_dof": 2, "nis_exact": 0}


PAR = _study()


def run_metrics(run_dir):
    ts = pd.read_csv(os.path.join(run_dir, "timeseries.csv"))
    meta = json.load(open(os.path.join(run_dir, "metadata.json")))
    m = {"run": os.path.abspath(run_dir), "experiment": meta.get("experiment_name"),
         "seed": meta.get("seed"), "duration_s": float(ts["t_rel"].iloc[-1])}
    out_mask = ts["gps_outage"].values.astype(bool)
    for k in EST:
        if k + "_ex" not in ts:
            continue
        ok = np.isfinite(ts[k + "_epos"].values)
        e = ts[ok]
        n3, n2 = nees(e, k)
        m.update({
            k + "_rmse_pos": float(np.sqrt(np.mean(e[k + "_epos"] ** 2))),
            k + "_rmse_x": float(np.sqrt(np.mean(e[k + "_ex"] ** 2))),
            k + "_rmse_y": float(np.sqrt(np.mean(e[k + "_ey"] ** 2))),
            k + "_rmse_yaw_deg": float(np.degrees(np.sqrt(np.mean(e[k + "_eyaw"] ** 2)))),
            k + "_mean_pos_err": float(np.mean(e[k + "_epos"])),
            k + "_max_pos_err": float(np.max(e[k + "_epos"])),
            k + "_final_pos_err": float(e[k + "_epos"].iloc[-1]),
            k + "_nees_mean": float(np.mean(n3)),
            k + "_nees_pos_mean": float(np.mean(n2)),
            k + "_nees_frac_in_95": frac_in(n3, 3),
        })
        plen = float(np.sum(np.hypot(np.diff(e["gt_x"]), np.diff(e["gt_y"]))))
        m[k + "_path_len_m"] = plen
        m[k + "_final_err_per_100m"] = float(e[k + "_epos"].iloc[-1] / plen * 100.0)
        rec = recovery_time(ts, k, PAR)
        if rec is not None:
            m[k + "_recovery_time_s"] = rec
        om = out_mask[ok]
        if om.any():
            m[k + "_rmse_pos_outage"] = float(np.sqrt(np.mean(e[k + "_epos"][om] ** 2)))
            m[k + "_max_pos_err_outage"] = float(np.max(e[k + "_epos"][om]))
    r = nis(run_dir, ts["t"].iloc[0], ts["t"].iloc[-1])
    if r:
        m.update({"fused_" + key: val for key, val in r.items()})
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    return m, ts


# --------------------------------------------------------------------------- #
def plot_run(run_dir, ts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    a.plot(ts["gt_x"], ts["gt_y"], "g-", lw=2, label="ground truth")
    try:
        g = pd.read_csv(os.path.join(run_dir, "topics", "gps_odometry.csv"))
        a.plot(g["x"], g["y"], "r.", ms=3, label="GPS (navsat)")
    except FileNotFoundError:
        pass
    for k, c, lab in (("dr", "tab:orange", "dead reckoning"), ("fused", "tab:blue", "EKF fusion")):
        if k + "_x" in ts:
            a.plot(ts[k + "_x"], ts[k + "_y"], color=c, lw=1.2, label=lab)
    a.set_aspect("equal"); a.set_xlabel("x / East [m]"); a.set_ylabel("y / North [m]")
    a.legend(); a.set_title("Trajectory (map frame)")

    for row, (k, lab) in enumerate((("dr", "dead reckoning"), ("fused", "EKF fusion"))):
        if k + "_epos" not in ts:
            continue
        a = ax[row, 1] if row == 0 else ax[1, 0]
        sig = np.sqrt(ts[k + "_cov_xx"] + ts[k + "_cov_yy"])
        a.plot(ts["t_rel"], ts[k + "_epos"], label="|position error|")
        a.plot(ts["t_rel"], 3 * sig, "k--", lw=0.8, label="3 sqrt(Pxx+Pyy)")
        _shade_outages(a, ts)
        a.set_xlabel("t since start [s]"); a.set_ylabel("[m]"); a.set_title(lab); a.legend()

    a = ax[1, 1]
    lo, hi = chi2.ppf([0.025, 0.975], 3)
    for k, c in (("dr", "tab:orange"), ("fused", "tab:blue")):
        if k + "_ex" in ts:
            n3, _ = nees(ts, k)
            a.semilogy(ts["t_rel"], n3, color=c, lw=0.8, label=k)
    a.axhline(lo, color="k", ls=":", lw=0.8); a.axhline(hi, color="k", ls=":", lw=0.8,
                                                        label="95 % chi2(3)")
    _shade_outages(a, ts)
    a.set_xlabel("t since start [s]"); a.set_title("NEES (x, y, yaw)"); a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plots.png"), dpi=110)
    plt.close(fig)


def _shade_outages(a, ts):
    o = ts["gps_outage"].values.astype(bool)
    if o.any():
        t = ts["t_rel"].values
        edges = np.flatnonzero(np.diff(np.r_[0, o.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            a.axvspan(t[s], t[e - 1], color="grey", alpha=0.2, lw=0)


# --------------------------------------------------------------------------- #
def summarize(results, out_dir, plots):
    os.makedirs(out_dir, exist_ok=True)
    runs = pd.DataFrame([m for m, _ in results])
    runs.to_csv(os.path.join(out_dir, "summary_runs.csv"), index=False)
    num = runs.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    num["experiment"] = runs["experiment"]
    agg = num.groupby("experiment").agg(["mean", "std", "count"])
    agg.columns = ["%s_%s" % c for c in agg.columns]
    agg.to_csv(os.path.join(out_dir, "summary_experiments.csv"))

    for exp in runs["experiment"].unique():
        series = [ts for m, ts in results if m["experiment"] == exp]
        n = len(series)
        if n < 2:
            continue
        grid = series[0]["t_rel"].round(6)
        df = pd.DataFrame({"t_rel": grid})
        for k in EST:
            if k + "_ex" not in series[0]:
                continue
            stack = []
            for ts in series:
                n3, _ = nees(ts, k)
                stack.append(pd.Series(n3, index=ts["t_rel"].round(6)).reindex(grid).values)
            df[k + "_anees"] = np.nanmean(np.vstack(stack), axis=0)
        lo, hi = chi2.ppf([0.025, 0.975], 3 * n) / n
        df["chi2_lo"], df["chi2_hi"], df["n_runs"] = lo, hi, n
        df.to_csv(os.path.join(out_dir, "anees_%s.csv" % exp), index=False)
        frac = {k: float(np.mean((df[k + "_anees"] >= lo) & (df[k + "_anees"] <= hi)))
                for k in EST if k + "_anees" in df}
        print("  ANEES %-26s N=%-3d bounds [%.2f, %.2f]  " % (exp, n, lo, hi) +
              "  ".join("%s: mean %.2f, %.0f %% in bounds" % (k, df[k + "_anees"].mean(), 100 * f)
                        for k, f in frac.items()))
        if plots:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, a = plt.subplots(figsize=(10, 4))
            for k, c in (("dr", "tab:orange"), ("fused", "tab:blue")):
                if k + "_anees" in df:
                    a.semilogy(df["t_rel"], df[k + "_anees"], color=c, label=k)
            a.axhline(lo, color="k", ls=":"); a.axhline(hi, color="k", ls=":", label="95 % bounds")
            _shade_outages(a, series[0])
            a.set_title("ANEES, %s (N = %d)" % (exp, n)); a.set_xlabel("t since start [s]")
            a.legend(); fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "anees_%s.png" % exp), dpi=110)
            plt.close(fig)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (bag_to_csv output)")
    ap.add_argument("--summary", help="write Monte Carlo summary files to this directory")
    ap.add_argument("--plots", action="store_true", help="also write PNG plots")
    a = ap.parse_args()
    results = []
    for d in a.runs:
        m, ts = run_metrics(d)
        results.append((m, ts))
        if a.plots:
            plot_run(d, ts)
        print("%-40s dr: RMSE %.3f m  NEES %.2f | fused: RMSE %.3f m  NEES %.2f  NIS %s" % (
            os.path.relpath(d), m.get("dr_rmse_pos", np.nan), m.get("dr_nees_mean", np.nan),
            m.get("fused_rmse_pos", np.nan), m.get("fused_nees_mean", np.nan),
            "%.2f" % m["fused_nis_mean"] if "fused_nis_mean" in m else "n/a"))
    if a.summary:
        summarize(results, a.summary, a.plots)
        print("summary written to %s" % a.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
