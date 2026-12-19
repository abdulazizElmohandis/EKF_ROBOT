#!/usr/bin/env python3
"""
bag_to_csv: export an MCT653 results bag to analysis-ready CSV files.

    rosrun mct653_bringup bag_to_csv.py results.bag --out OUT_DIR [--rate 20]

Produces
  OUT_DIR/timeseries.csv     one row per time step on a UNIFORM grid (t_rel = 0,
                             1/rate, ... from experiment start to done). Ground
                             truth and both EKF estimates + covariances are
                             interpolated onto the grid; error columns included.
                             Runs replayed from the same reference bag share the
                             exact same grid -> direct Monte Carlo averaging.
  OUT_DIR/topics/*.csv       every message of every stream at its own header
                             stamp (no interpolation): ground truth, raw and
                             noisy sensors, GPS outage flags, navsat output, EKFs.
  OUT_DIR/metadata.json      parameter snapshots (seed, noise, EKF, datum, ...),
                             experiment start/end, per-topic message counts and
                             measured rates, git revision, export settings.

All times are simulation time [s] taken from message header stamps (never bag
receive time), so data from different topics is directly comparable.

Conventions: angles in rad (yaw wrapped to [-pi, pi)), map frame = ENU at the
GPS datum. The dead-reckoning EKF (odom frame) is compared with ground truth
directly: odom == map at t = 0 by construction (see README).
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import rosbag

# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3

ESTIMATORS = {"dr": "/ekf/local/odometry", "fused": "/ekf/global/odometry"}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rpy_of(q):
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    return roll, pitch, yaw_of(q)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def stamp(msg):
    return msg.header.stamp.to_sec()


def geodetic_to_enu(lat, lon, alt, lat0, lon0, alt0):
    """Exact WGS-84 geodetic -> local ENU (via ECEF), vectorised."""
    def ecef(la, lo, h):
        la, lo = np.radians(la), np.radians(lo)
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(la) ** 2)
        return np.array([(n + h) * np.cos(la) * np.cos(lo),
                         (n + h) * np.cos(la) * np.sin(lo),
                         (n * (1.0 - WGS84_E2) + h) * np.sin(la)])
    d = ecef(np.asarray(lat, float), np.asarray(lon, float), np.asarray(alt, float)) - \
        ecef(lat0, lon0, alt0).reshape(3, *([1] * np.ndim(lat)))
    la0, lo0 = math.radians(lat0), math.radians(lon0)
    e = -math.sin(lo0) * d[0] + math.cos(lo0) * d[1]
    n = (-math.sin(la0) * math.cos(lo0) * d[0] - math.sin(la0) * math.sin(lo0) * d[1]
         + math.cos(la0) * d[2])
    u = (math.cos(la0) * math.cos(lo0) * d[0] + math.cos(la0) * math.sin(lo0) * d[1]
         + math.sin(la0) * d[2])
    return e, n, u


# --------------------------------------------------------------------------- #
#  per-topic row extractors (msg -> dict)
# --------------------------------------------------------------------------- #
def odom_row(m):
    p, q, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
    c, tc = m.pose.covariance, m.twist.covariance
    return {"t": stamp(m), "x": p.x, "y": p.y, "z": p.z, "yaw": yaw_of(q),
            "vx": tw.linear.x, "vy": tw.linear.y, "wz": tw.angular.z,
            "cov_xx": c[0], "cov_xy": c[1], "cov_xyaw": c[5], "cov_yy": c[7],
            "cov_yyaw": c[11], "cov_yawyaw": c[35],
            "cov_vxvx": tc[0], "cov_vyvy": tc[7], "cov_wzwz": tc[35],
            "frame_id": m.header.frame_id, "child_frame_id": m.child_frame_id}


def ground_truth_row(m):
    r = odom_row(m)
    # p3d twist is expressed in the world frame -> also provide body-frame speeds
    vxw, vyw = r["vx"], r["vy"]
    c, s = math.cos(r["yaw"]), math.sin(r["yaw"])
    r.update({"vx_world": vxw, "vy_world": vyw, "v_body": c * vxw + s * vyw,
              "vy_body": -s * vxw + c * vyw})
    for k in ("vx", "vy", "cov_xx", "cov_xy", "cov_xyaw", "cov_yy", "cov_yyaw", "cov_yawyaw",
              "cov_vxvx", "cov_vyvy", "cov_wzwz"):
        r.pop(k)
    return r


def imu_row(m):
    roll, pitch, yaw = rpy_of(m.orientation)
    return {"t": stamp(m), "roll": roll, "pitch": pitch, "yaw": yaw,
            "gx": m.angular_velocity.x, "gy": m.angular_velocity.y, "gz": m.angular_velocity.z,
            "ax": m.linear_acceleration.x, "ay": m.linear_acceleration.y,
            "az": m.linear_acceleration.z,
            "cov_yaw": m.orientation_covariance[8], "cov_gz": m.angular_velocity_covariance[8]}


def gps_row(m):
    c = m.position_covariance
    return {"t": stamp(m), "status": m.status.status, "latitude": m.latitude,
            "longitude": m.longitude, "altitude": m.altitude,
            "cov_e": c[0], "cov_n": c[4], "cov_u": c[8], "cov_type": m.position_covariance_type}


def outage_row(m):
    return {"t": stamp(m), "outage_active": int(m.outage_active),
            "window_index": m.window_index, "t_rel_msg": m.t_rel}


TOPICS = {   # topic: (csv name, extractor)
    "/ground_truth/odom": ("ground_truth", ground_truth_row),
    "/ekf/local/odometry": ("ekf_local", odom_row),
    "/ekf/global/odometry": ("ekf_global", odom_row),
    "/gps/odometry": ("gps_odometry", odom_row),
    "/sensors/raw/odom": ("odom_raw", odom_row),
    "/sensors/noisy/odom": ("odom_noisy", odom_row),
    "/sensors/raw/imu": ("imu_raw", imu_row),
    "/sensors/noisy/imu": ("imu_noisy", imu_row),
    "/sensors/raw/gps": ("gps_raw", gps_row),
    "/sensors/noisy/gps": ("gps_noisy", gps_row),
    "/sensors/gps/outage_status": ("gps_outage", outage_row),
}
SNAPSHOT_TOPICS = ("/experiment/params", "/reference/params")
EVENT_TOPICS = ("/experiment/start_time", "/experiment/done")


# --------------------------------------------------------------------------- #
def read_bag(path):
    rows = {name: [] for name, _ in TOPICS.values()}
    snapshots, events = {}, {}
    wanted = list(TOPICS) + list(SNAPSHOT_TOPICS) + list(EVENT_TOPICS)
    with rosbag.Bag(path) as bag:
        info = {"path": os.path.abspath(path), "bag_start": bag.get_start_time(),
                "bag_end": bag.get_end_time(),
                "message_counts": {t: v.message_count for t, v in
                                   bag.get_type_and_topic_info().topics.items()}}
        for topic, msg, _ in bag.read_messages(topics=wanted):
            if topic in TOPICS:
                name, fn = TOPICS[topic]
                rows[name].append(fn(msg))
            elif topic in SNAPSHOT_TOPICS:
                snapshots[topic] = json.loads(msg.data)
            elif topic in EVENT_TOPICS and topic not in events:
                events[topic] = msg.data.to_sec()
    tables = {}
    for name, r in rows.items():
        if r:
            df = pd.DataFrame(r).sort_values("t", kind="mergesort")
            # rosbag may contain a latched message twice; keep unique stamps
            tables[name] = df.drop_duplicates(subset="t", keep="first").reset_index(drop=True)
    return tables, snapshots, events, info


def add_gps_enu(tables, datum):
    lat0, lon0 = datum[0], datum[1]
    for name in ("gps_raw", "gps_noisy"):
        if name in tables:
            df = tables[name]
            e, n, u = geodetic_to_enu(df["latitude"].values, df["longitude"].values,
                                      df["altitude"].values, lat0, lon0, 0.0)
            df["east"], df["north"], df["up"] = e, n, u


def interp(df, col, t):
    """Linear interpolation onto t (NaN outside the data range)."""
    return np.interp(t, df["t"].values, df[col].values, left=np.nan, right=np.nan)


def interp_angle(df, col, t):
    return wrap(np.interp(t, df["t"].values, np.unwrap(df[col].values),
                          left=np.nan, right=np.nan))


def hold(df, col, t, default=np.nan):
    """Zero-order hold (last value at or before t)."""
    idx = np.searchsorted(df["t"].values, t, side="right") - 1
    out = np.where(idx >= 0, df[col].values[np.clip(idx, 0, None)], default)
    return out


def build_timeseries(tables, t0, t_end, rate):
    n = int(math.floor((t_end - t0) * rate + 1e-9)) + 1
    t_rel = np.round(np.arange(n) / rate, 9)
    t = t0 + t_rel
    ts = pd.DataFrame({"t": t, "t_rel": t_rel})
    gt = tables["ground_truth"]
    ts["gt_x"], ts["gt_y"] = interp(gt, "x", t), interp(gt, "y", t)
    ts["gt_yaw"] = interp_angle(gt, "yaw", t)
    ts["gt_v"], ts["gt_wz"] = interp(gt, "v_body", t), interp(gt, "wz", t)
    for key, topic in ESTIMATORS.items():
        name = TOPICS[topic][0]
        if name not in tables:
            continue
        df = tables[name]
        ts[key + "_x"], ts[key + "_y"] = interp(df, "x", t), interp(df, "y", t)
        ts[key + "_yaw"] = interp_angle(df, "yaw", t)
        ts[key + "_v"], ts[key + "_wz"] = interp(df, "vx", t), interp(df, "wz", t)
        for c in ("cov_xx", "cov_xy", "cov_yy", "cov_xyaw", "cov_yyaw", "cov_yawyaw"):
            ts["%s_%s" % (key, c)] = interp(df, c, t)
        ts[key + "_ex"] = ts[key + "_x"] - ts["gt_x"]
        ts[key + "_ey"] = ts[key + "_y"] - ts["gt_y"]
        ts[key + "_eyaw"] = wrap(ts[key + "_yaw"] - ts["gt_yaw"])
        ts[key + "_epos"] = np.hypot(ts[key + "_ex"], ts[key + "_ey"])
    if "gps_outage" in tables:
        ts["gps_outage"] = hold(tables["gps_outage"], "outage_active", t, default=0).astype(int)
    else:
        ts["gps_outage"] = 0
    return ts


def topic_rates(tables):
    out = {}
    for name, df in tables.items():
        if len(df) > 1:
            dt = np.diff(df["t"].values)
            out[name] = {"count": int(len(df)), "mean_rate_hz": float((len(df) - 1) / (df["t"].iloc[-1] - df["t"].iloc[0])),
                         "dt_min": float(dt.min()), "dt_max": float(dt.max())}
    return out


def git_revision(path):
    try:
        root = subprocess.check_output(["git", "-C", path, "rev-parse", "--show-toplevel"],
                                       stderr=subprocess.DEVNULL).decode().strip()
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True)
        dirty = subprocess.check_output(["git", "-C", root, "status", "--porcelain", "src"]).decode().strip()
        return {"commit": head.stdout.decode().strip() if head.returncode == 0 else None,
                "dirty": bool(dirty)}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def export(bag_path, out_dir, rate):
    tables, snapshots, events, info = read_bag(bag_path)
    if "ground_truth" not in tables:
        raise SystemExit("bag has no /ground_truth/odom -- not an MCT653 results bag?")
    params = snapshots.get("/experiment/params", {})
    datum = (params.get("navsat_transform", {}).get("datum")
             or snapshots.get("/reference/params", {}).get("navsat_transform", {}).get("datum"))
    if datum is None:   # fall back to the shared datum file
        import rospkg
        import yaml
        f = os.path.join(rospkg.RosPack().get_path("mct653_description"), "config", "gps_datum.yaml")
        datum = yaml.safe_load(open(f))["datum"]
    add_gps_enu(tables, datum)

    starts = [df["t"].iloc[0] for k, df in tables.items() if k in ("ground_truth", "ekf_local", "ekf_global")]
    ends = [df["t"].iloc[-1] for k, df in tables.items() if k in ("ground_truth", "ekf_local", "ekf_global")]
    t0 = events.get("/experiment/start_time", max(starts))
    t_end = min(events.get("/experiment/done", min(ends)), min(ends))
    ts = build_timeseries(tables, t0, t_end, rate)

    os.makedirs(os.path.join(out_dir, "topics"), exist_ok=True)
    ts.to_csv(os.path.join(out_dir, "timeseries.csv"), index=False, float_format="%.9g")
    for name, df in tables.items():
        df = df.copy()
        df.insert(1, "t_rel", df["t"] - t0)
        df.to_csv(os.path.join(out_dir, "topics", name + ".csv"), index=False, float_format="%.12g")

    meta = {
        "experiment_name": params.get("experiment_name"),
        "seed": _effective_seed(params),
        "experiment_start_time": events.get("/experiment/start_time"),
        "experiment_done_time": events.get("/experiment/done"),
        "timeseries": {"rate_hz": rate, "t0": t0, "t_end": t_end, "rows": int(len(ts))},
        "gps_datum": datum,
        "bag": info,
        "measured_rates": topic_rates(tables),
        "git": git_revision(os.path.dirname(os.path.abspath(__file__))),
        "params": params,
        "reference_params": snapshots.get("/reference/params"),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
    return ts, meta


def _effective_seed(params):
    sn = params.get("sensor_noise", {})
    override = sn.get("seed_override", -1)
    return override if override is not None and int(override) >= 0 else sn.get("seed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--rate", type=float, default=20.0, help="time-series grid rate [Hz] (default 20)")
    a = ap.parse_args()
    ts, meta = export(a.bag, a.out, a.rate)
    print("exported %d rows (%.1f s at %.1f Hz) + %d topic tables -> %s"
          % (len(ts), meta["timeseries"]["t_end"] - meta["timeseries"]["t0"], a.rate,
             len(meta["measured_rates"]), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
