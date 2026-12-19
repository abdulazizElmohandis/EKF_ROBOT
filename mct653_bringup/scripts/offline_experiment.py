#!/usr/bin/env python3
"""
offline_experiment: Layer 1 of the study. Runs the custom 3-state EKF (ekf3.py)
on the recorded reference trajectory with exactly the seeded noise streams of the
ROS sensor_noise node, WITHOUT ROS master / Gazebo. ~5 s per run, so 30 seeds x
all presets x both variants are practical.

    offline_experiment.py cache  --reference lawnmower        # once: reference.bag -> arrays.npz
    offline_experiment.py run    --reference lawnmower --experiment baseline --seed 1 [--variant field]
    offline_experiment.py batch  [--experiments ...] [--seeds 1-30] [--variants field ideal_lab] [--jobs 4]

Output (same schema as the ROS runs, so evaluate.py works on both):
    data/offline/<variant>/<reference>/<experiment>/seed_NNNN/
        timeseries.csv  metadata.json  metrics.json  topics/nis_exact.csv  experiment.yaml
Estimators: dr = EKF3 without GPS (odometry + IMU), fused = EKF3 with GPS.
Both run in the same loop on the same noisy samples; they differ only in GPS.
NIS is EXACT here: nu and S are taken inside the filter at every GPS update.

Noise generation is call-for-call identical to sensor_noise_node.py (same
classes, rate limiters, per-sensor streams, draws during outages), see
test_offline_equivalence for the check against a recorded ROS results bag.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate  # noqa: E402
from run_experiment import (BRINGUP, TRAJECTORY_DIR, RP, deep_merge, default_data_dir,  # noqa: E402
                            parse_seeds, resolve_experiment)

from mct653_sim import noise_models as nm  # noqa: E402
from mct653_sim.ekf3 import Ekf3, wrap  # noqa: E402

SIM = RP.get_path("mct653_sim")
LOC = RP.get_path("mct653_localization")
DESC = RP.get_path("mct653_description")
STUDY = yaml.safe_load(open(os.path.join(BRINGUP, "config", "study.yaml")))


def load_yaml(p):
    return yaml.safe_load(open(p)) or {}


# --------------------------------------------------------------------------- #
#  reference cache
# --------------------------------------------------------------------------- #
def cache_path(data_dir, ref):
    return os.path.join(data_dir, "reference", ref, "arrays.npz")


def build_cache(data_dir, ref):
    """reference.bag -> compact numpy arrays (ground truth + raw sensors in ENU)."""
    import rosbag
    from tf.transformations import euler_from_quaternion
    import bag_to_csv
    bag_path = os.path.join(data_dir, "reference", ref, "reference.bag")
    datum = load_yaml(os.path.join(DESC, "config", "gps_datum.yaml"))["datum"]
    gt, od, imu, gps, ev = [], [], [], [], {}
    with rosbag.Bag(bag_path) as bag:
        for topic, m, _ in bag.read_messages(topics=[
                "/ground_truth/odom", "/sensors/raw/odom", "/sensors/raw/imu", "/sensors/raw/gps",
                "/experiment/start_time", "/experiment/done"]):
            if topic == "/ground_truth/odom":
                q = m.pose.pose.orientation
                yaw = bag_to_csv.yaw_of(q)
                vx, vy = m.twist.twist.linear.x, m.twist.twist.linear.y
                gt.append((m.header.stamp.to_sec(), m.pose.pose.position.x, m.pose.pose.position.y,
                           yaw, math.cos(yaw) * vx + math.sin(yaw) * vy, m.twist.twist.angular.z))
            elif topic == "/sensors/raw/odom":
                od.append((m.header.stamp.to_sec(), m.twist.twist.linear.x, m.twist.twist.angular.z))
            elif topic == "/sensors/raw/imu":
                q = m.orientation
                r, p, y = euler_from_quaternion([q.x, q.y, q.z, q.w])
                imu.append((m.header.stamp.to_sec(), r, p, y, m.angular_velocity.x,
                            m.angular_velocity.y, m.angular_velocity.z, m.linear_acceleration.x,
                            m.linear_acceleration.y, m.linear_acceleration.z))
            elif topic == "/sensors/raw/gps":
                e, n, _u = bag_to_csv.geodetic_to_enu(m.latitude, m.longitude, m.altitude,
                                                      datum[0], datum[1], 0.0)
                gps.append((m.header.stamp.to_sec(), float(e), float(n)))
            elif topic not in ev:
                ev[topic] = m.data.to_sec()

    def arr(rows):
        a = np.array(rows, dtype=float)
        a = a[np.argsort(a[:, 0], kind="mergesort")]
        _, idx = np.unique(a[:, 0], return_index=True)       # drop latched duplicates
        return a[idx]
    np.savez_compressed(cache_path(data_dir, ref), gt=arr(gt), odom=arr(od), imu=arr(imu),
                        gps=arr(gps), t_start=ev["/experiment/start_time"],
                        t_done=ev["/experiment/done"])


def load_reference(data_dir, ref):
    p = cache_path(data_dir, ref)
    if not os.path.isfile(p):
        build_cache(data_dir, ref)
    z = np.load(p)
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- #
#  configuration (same merge order as the ROS launch files)
# --------------------------------------------------------------------------- #
def base_config():
    sn = load_yaml(os.path.join(SIM, "config", "sensor_noise.yaml"))
    sn["gps"]["outages"] = load_yaml(os.path.join(SIM, "config", "gps_outages.yaml"))
    robot = load_yaml(os.path.join(DESC, "config", "robot.yaml"))
    return {"sensor_noise": sn, "ekf3": load_yaml(os.path.join(LOC, "config", "ekf3.yaml"))["ekf3"],
            "robot": robot}


def full_config(exp_cfg):
    cfg = base_config()
    cfg["sensor_noise"] = deep_merge(cfg["sensor_noise"], exp_cfg.get("sensor_noise", {}))
    cfg["ekf3"] = deep_merge(cfg["ekf3"], exp_cfg.get("ekf3", {}))
    return cfg


# --------------------------------------------------------------------------- #
#  noisy sensor streams: call-for-call identical to sensor_noise_node.py
# --------------------------------------------------------------------------- #
def noisy_streams(ref, cfg, seed):
    sn, wheel_sep = cfg["sensor_noise"], float(cfg["robot"]["wheel"]["separation"])
    o, i, g = sn["odom"], sn["imu"], sn["gps"]
    slip = nm.WheelSlip(nm.make_rng(seed, "slip"), o["slip"]["run_std"], o["slip"]["gm_std"],
                        o["slip"]["gm_tau"])
    odom_m = nm.WheelOdometryNoise(nm.make_rng(seed, "odom"), wheel_sep, o["left_scale_error"],
                                   o["right_scale_error"], o["wheel_speed_noise_std"],
                                   o["scale_error_std"], slip=slip)
    imu_m = nm.ImuNoise(nm.make_rng(seed, "imu"), i["yaw_noise_std"], i["yaw_bias"],
                        i["rollpitch_noise_std"], i["gyro_noise_std"], i["gyro_bias_initial_std"],
                        i["gyro_bias_walk_std"], i["accel_noise_std"],
                        yaw_drift=nm.GaussMarkov(nm.make_rng(seed, "yawbias"), i["yaw_drift_std"],
                                                 i["yaw_drift_tau"]))
    gps_m = nm.GpsNoise(nm.make_rng(seed, "gps"), g["horizontal_noise_std"], g["vertical_noise_std"],
                        g["bias_std"], g["bias_tau"])
    outages = nm.OutageSchedule(g["outages"]["windows"])
    t0 = float(ref["t_start"])
    ev = []                                    # (t, priority, kind, a, b)
    lim, last = nm.RateLimiter(o["rate"]), None
    for t, v, w in ref["odom"]:
        if lim.accept(t):
            dt = 0.0 if last is None else t - last
            last = t
            ev.append((t, 0, "odom") + odom_m.corrupt(v, w, dt))
    lim, last = nm.RateLimiter(i["rate"]), None
    for r in ref["imu"]:
        t = r[0]
        if lim.accept(t):
            dt = 0.0 if last is None else t - last
            last = t
            _, _, yaw, gyro, _ = imu_m.corrupt(r[1], r[2], r[3], r[4:7], r[7:10], dt)
            ev.append((t, 1, "imu", yaw, float(gyro[2])))
    lim, last = nm.RateLimiter(g["rate"]), None
    for t, e, n in ref["gps"]:
        if lim.accept(t):
            dt = 0.0 if last is None else t - last
            last = t
            de, dn, _ = gps_m.sample_enu(dt)            # drawn even during an outage
            if outages.window_index(t - t0) < 0:
                ev.append((t, 2, "gps", e + de, n + dn))
    ev.sort(key=lambda r: (r[0], r[1]))
    return ev, outages


# --------------------------------------------------------------------------- #
#  one run
# --------------------------------------------------------------------------- #
def simulate(ref, exp_cfg, seed, csv_rate):
    cfg = full_config(exp_cfg)
    sn, ek = cfg["sensor_noise"], cfg["ekf3"]
    ev, outages = noisy_streams(ref, cfg, seed)
    use_yaw = bool(ek["use_imu_yaw"])
    oa, ia, ga = sn["odom"]["assumed"], sn["imu"]["assumed"], sn["gps"]["assumed"]
    sv = float(oa["vx_std"])
    sw = float(oa["wz_std"] if use_yaw else ia["angular_velocity_std"])
    s_yaw, s_gps = float(ia["yaw_std"]), float(ga["horizontal_std"])

    mk = lambda: Ekf3(ek["x0"], np.asarray(ek["p0_std"]) ** 2, ek["q_pos"], ek["q_yaw"])
    filt = {"dr": mk(), "fused": mk()}
    t0, t_done = float(ref["t_start"]), float(ref["t_done"])
    n = int(math.floor((t_done - t0) * csv_rate + 1e-9)) + 1
    t_rel = np.round(np.arange(n) / csv_rate, 9)
    grid = t0 + t_rel
    # merge sensor events and output grid times (grid after sensors at equal stamps)
    items = ev + [(t, 3, "grid", k) for k, t in enumerate(grid)]
    items.sort(key=lambda r: (r[0], r[1]))

    out = {k: np.full((n, 9), np.nan) for k in filt}     # x y yaw cxx cxy cyy cxyaw cyyaw cyawyaw
    nis_rows, v_hold, w_hold, t_last = [], 0.0, 0.0, None
    for it in items:
        t, kind = it[0], it[2]
        if t_last is not None and t > t_last:
            for f in filt.values():
                f.predict(v_hold, w_hold, t - t_last, sv, sw)
        t_last = t if t_last is None or t > t_last else t_last
        if kind == "odom":
            v_hold = it[3]
            if use_yaw:
                w_hold = it[4]
        elif kind == "imu":
            if use_yaw:
                for f in filt.values():
                    f.update_yaw(it[3], s_yaw)
            else:
                w_hold = it[4]
        elif kind == "gps":
            nu, S, nis = filt["fused"].update_gps(it[3:5], s_gps)
            nis_rows.append((t, t - t0, nu[0], nu[1], S[0, 0], S[0, 1], S[1, 1], nis))
        else:                                     # grid: record (state already predicted to t)
            for k, f in filt.items():
                P = f.P
                out[k][it[3]] = (f.x[0], f.x[1], f.x[2], P[0, 0], P[0, 1], P[1, 1], P[0, 2],
                                 P[1, 2], P[2, 2])

    gt = ref["gt"]
    ts = pd.DataFrame({"t": grid, "t_rel": t_rel})
    ts["gt_x"], ts["gt_y"] = np.interp(grid, gt[:, 0], gt[:, 1]), np.interp(grid, gt[:, 0], gt[:, 2])
    ts["gt_yaw"] = wrap(np.interp(grid, gt[:, 0], np.unwrap(gt[:, 3])))
    ts["gt_v"], ts["gt_wz"] = np.interp(grid, gt[:, 0], gt[:, 4]), np.interp(grid, gt[:, 0], gt[:, 5])
    for k, a in out.items():
        for j, c in enumerate(("x", "y", "yaw", "cov_xx", "cov_xy", "cov_yy", "cov_xyaw",
                               "cov_yyaw", "cov_yawyaw")):
            ts["%s_%s" % (k, c)] = a[:, j]
        ts[k + "_ex"], ts[k + "_ey"] = ts[k + "_x"] - ts.gt_x, ts[k + "_y"] - ts.gt_y
        ts[k + "_eyaw"] = wrap(ts[k + "_yaw"] - ts.gt_yaw)
        ts[k + "_epos"] = np.hypot(ts[k + "_ex"], ts[k + "_ey"])
    ts["gps_outage"] = [int(outages.window_index(t) >= 0) for t in t_rel]
    nis_df = pd.DataFrame(nis_rows, columns=["t", "t_rel", "nu_x", "nu_y", "S_xx", "S_xy", "S_yy", "nis"])
    return ts, nis_df, cfg


def run_one(data_dir, ref_name, ref, exp_cfg, seed, force=False):
    exp, variant = exp_cfg["experiment_name"], exp_cfg["variant_name"]
    run_dir = os.path.join(data_dir, "offline", variant, ref_name, exp, "seed_%04d" % seed)
    if os.path.isfile(os.path.join(run_dir, "metrics.json")) and not force:
        return run_dir
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(os.path.join(run_dir, "topics"))
    ts, nis_df, cfg = simulate(ref, exp_cfg, seed, STUDY["analysis"]["csv_rate"])
    ts.to_csv(os.path.join(run_dir, "timeseries.csv"), index=False, float_format="%.9g")
    nis_df.to_csv(os.path.join(run_dir, "topics", "nis_exact.csv"), index=False, float_format="%.9g")
    yaml.safe_dump(exp_cfg, open(os.path.join(run_dir, "experiment.yaml"), "w"), sort_keys=False)
    json.dump({"experiment_name": exp, "variant": variant, "seed": seed, "source": "offline_ekf3",
               "reference": ref_name, "params": cfg}, open(os.path.join(run_dir, "metadata.json"), "w"),
              indent=1, default=str)
    evaluate.run_metrics(run_dir)
    return run_dir


def _job(args):
    data_dir, ref_name, exp_cfg, seed, force = args
    return run_one(data_dir, ref_name, load_reference(data_dir, ref_name), exp_cfg, seed, force)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument("--force", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cache").add_argument("--reference", default=STUDY["reference"])
    for name in ("run", "batch"):
        p = sub.add_parser(name)
        p.add_argument("--reference", default=STUDY["reference"])
        p.add_argument("--set", action="append", metavar="PARAM=VALUE")
        if name == "run":
            p.add_argument("--experiment", default="baseline")
            p.add_argument("--variant", default="field")
            p.add_argument("--seed", type=int, default=1)
        else:
            p.add_argument("--experiments", nargs="+", default=STUDY["presets"])
            p.add_argument("--variants", nargs="+", default=STUDY["variants"])
            p.add_argument("--seeds", default=STUDY["seeds"])
            p.add_argument("--jobs", type=int, default=4)
            p.add_argument("--name", help="output name when a single experiment is given with --set")
    a = ap.parse_args()
    if a.cmd == "cache":
        build_cache(a.data_dir, a.reference)
        print("cached", cache_path(a.data_dir, a.reference))
        return 0
    if a.cmd == "run":
        exp = resolve_experiment(a.experiment, a.set, None, a.variant)
        d = run_one(a.data_dir, a.reference, load_reference(a.data_dir, a.reference), exp, a.seed, True)
        print(json.dumps(json.load(open(os.path.join(d, "metrics.json"))), indent=1))
        return 0
    load_reference(a.data_dir, a.reference)           # build the cache once, before forking
    jobs = []
    for variant in a.variants:
        for e in a.experiments:
            cfg = resolve_experiment(e, a.set, a.name if len(a.experiments) == 1 else None, variant)
            jobs += [(a.data_dir, a.reference, cfg, s, a.force) for s in parse_seeds(a.seeds)]
    print("[offline] %d runs on %d processes" % (len(jobs), a.jobs), flush=True)
    done = 0
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for _ in pool.map(_job, jobs, chunksize=2):
            done += 1
            if done % 30 == 0 or done == len(jobs):
                print("[offline] %d / %d" % (done, len(jobs)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
