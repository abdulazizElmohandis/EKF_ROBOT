#!/usr/bin/env python3
"""
run_experiment: reproducible MCT653 experiment runner (two-stage workflow).

  STAGE 1  record a reference run in Gazebo (once per trajectory):
    run_experiment.py reference --trajectory lawnmower [--name lawnmower] [--gui]
      -> data/reference/<name>/reference.bag   (ground truth + raw sensors)

  STAGE 2  run experiments offline on that reference (no Gazebo):
    run_experiment.py run   --reference lawnmower --experiment baseline --seed 1
    run_experiment.py batch --reference lawnmower --experiments baseline gps_outage_60s \\
                            --seeds 1-30 [--jobs 2] [--variant ideal_lab] [--plots]
      -> data/results/<variant>/<reference>/<experiment>/seed_NNNN/
             results.bag  timeseries.csv  topics/*.csv  metadata.json  metrics.json
             experiment.yaml (exact overrides used)  launch.log  ros_log/
      -> data/results/<variant>/<reference>/summary/  (batch: Monte Carlo summary + ANEES)

  Ad-hoc parameter sweeps without writing files:
    run_experiment.py batch --reference lawnmower --experiment baseline \\
        --set sensor_noise/gps/rate=5 --name gps_5hz --seeds 1-10

Each run gets its own ROS master port and log directory, so runs are isolated
(and can run in parallel with --jobs). After every run the ROS logs are
scanned and any WARN/ERROR/FATAL line is reported and stored in metadata.json.
"""
import argparse
import concurrent.futures as cf
import copy
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time

import rosbag
import rospkg
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_to_csv  # noqa: E402
import evaluate    # noqa: E402

RP = rospkg.RosPack()
BRINGUP = RP.get_path("mct653_bringup")
EXPERIMENT_DIR = os.path.join(BRINGUP, "config", "experiments")
VARIANT_DIR = os.path.join(BRINGUP, "config", "variants")
DEFAULT_SEEDS = "1-30"      # the study's fixed seed list: all variants/presets are paired on it
TRAJECTORY_DIR = os.path.join(RP.get_path("mct653_sim"), "config", "trajectories")
LOG_LINE = re.compile(r"^\S+\s+(WARN|ERROR|FATAL)\s")
# matplotlib.pyplot is not thread-safe: serialise plotting across --jobs threads
PLOT_LOCK = threading.Lock()
SCREEN_LINE = re.compile(r"\[\s*(WARN|ERROR|FATAL)\]|^\s*(WARNING|ERROR)\b|Traceback", re.I)


def default_data_dir():
    if os.environ.get("MCT653_DATA_DIR"):
        return os.environ["MCT653_DATA_DIR"]
    # <ws>/src/mct653_bringup -> <ws>/data
    return os.path.abspath(os.path.join(BRINGUP, "..", "..", "data"))


def free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def parse_seeds(spec):
    seeds = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def set_path(d, path, value):
    keys = [k for k in path.strip("/").split("/") if k]
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def deep_merge(base, over):
    """Recursive dict merge; values in ``over`` win."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) \
            else copy.deepcopy(v)
    return out


def load_variant(variant):
    """'field' = the defaults in sensor_noise.yaml (empty overlay); others: config/variants/<name>.yaml."""
    if variant == "field":
        return {"variant_name": "field"}
    path = os.path.join(VARIANT_DIR, variant + ".yaml")
    if not os.path.isfile(path):
        raise SystemExit("unknown variant '%s' (looked in %s)" % (variant, VARIANT_DIR))
    return yaml.safe_load(open(path)) or {}


def resolve_experiment(name_or_path, sets, name, variant="field"):
    path = name_or_path if os.path.isfile(name_or_path) else \
        os.path.join(EXPERIMENT_DIR, name_or_path + ".yaml")
    if not os.path.isfile(path):
        raise SystemExit("experiment '%s' not found (looked in %s)" % (name_or_path, EXPERIMENT_DIR))
    cfg = deep_merge(load_variant(variant), yaml.safe_load(open(path)) or {})   # preset wins
    for s in sets or []:
        k, _, v = s.partition("=")
        set_path(cfg, k, yaml.safe_load(v))
    if name:
        cfg["experiment_name"] = name
    elif sets:
        cfg["experiment_name"] = cfg.get("experiment_name", "exp") + "+" + "+".join(
            re.sub(r"[^A-Za-z0-9_.=-]", "_", s.split("/")[-1]) for s in sets)
    cfg.setdefault("experiment_name", os.path.splitext(os.path.basename(path))[0])
    return cfg


def resolve_reference(ref, data_dir):
    if os.path.isfile(ref):
        return os.path.abspath(ref), os.path.basename(os.path.dirname(os.path.abspath(ref)))
    p = os.path.join(data_dir, "reference", ref, "reference.bag")
    if not os.path.isfile(p):
        raise SystemExit("reference '%s' not found (%s). Record it first with "
                         "'run_experiment.py reference'." % (ref, p))
    return p, ref


def scan_logs(run_dir, launch_log):
    """Collect WARN/ERROR/FATAL lines from rosout.log files and the launch console."""
    issues = []
    for root, _, files in os.walk(os.path.join(run_dir, "ros_log")):
        for f in files:
            if f.startswith("rosout") and f.endswith(".log"):
                for line in open(os.path.join(root, f), errors="replace"):
                    if LOG_LINE.match(line):
                        issues.append(line.strip())
    for line in open(launch_log, errors="replace"):
        if SCREEN_LINE.search(line):
            issues.append(line.strip())
    seen, out = set(), []
    for i in issues:             # rosout and screen often duplicate a line
        key = re.sub(r"[\d.]+", "#", i)[-160:]
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def roslaunch(args, run_dir, timeout, extra_env=None):
    port = free_port()
    env = dict(os.environ, ROS_MASTER_URI="http://localhost:%d" % port,
               ROS_LOG_DIR=os.path.join(run_dir, "ros_log"), PYTHONUNBUFFERED="1")
    env.update(extra_env or {})
    log_path = os.path.join(run_dir, "launch.log")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(["roslaunch", "-p", str(port)] + args, stdout=log,
                                stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.send_signal(subprocess.signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise RuntimeError("roslaunch timed out after %.0f s (see %s)" % (timeout, log_path))
    return rc, log_path


# --------------------------------------------------------------------------- #
def cmd_reference(a):
    traj_file = os.path.join(TRAJECTORY_DIR, a.trajectory + ".yaml")
    if not os.path.isfile(traj_file):
        raise SystemExit("unknown trajectory '%s' (see %s)" % (a.trajectory, TRAJECTORY_DIR))
    name = a.name or a.trajectory
    run_dir = os.path.join(a.data_dir, "reference", name)
    if os.path.exists(run_dir):
        if not a.force:
            raise SystemExit("%s exists (use --force to overwrite)" % run_dir)
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)
    bag = os.path.join(run_dir, "reference.bag")
    print("[reference] recording '%s' (trajectory %s) in Gazebo ..." % (name, a.trajectory))
    t = time.time()
    rc, log = roslaunch(["mct653_bringup", "reference.launch", "trajectory:=" + a.trajectory,
                         "bag:=" + bag, "gui:=" + str(a.gui).lower()],
                        run_dir, a.timeout,
                        {"GAZEBO_MASTER_URI": "http://localhost:%d" % free_port()})
    if not os.path.isfile(bag):
        raise SystemExit("no bag produced (exit code %s) - see %s" % (rc, log))
    with rosbag.Bag(bag) as b:
        info = {"name": name, "trajectory": a.trajectory, "bag": bag,
                "duration_s": b.get_end_time() - b.get_start_time(),
                "message_counts": {k: v.message_count for k, v in
                                   b.get_type_and_topic_info().topics.items()},
                "trajectory_config": yaml.safe_load(open(traj_file)),
                "wall_time_s": time.time() - t}
    info["log_issues"] = scan_logs(run_dir, log)
    json.dump(info, open(os.path.join(run_dir, "reference_info.json"), "w"), indent=2)
    print("[reference] done: %.1f s of data, %d log issues -> %s"
          % (info["duration_s"], len(info["log_issues"]), bag))
    for i in info["log_issues"]:
        print("    ! " + i)


def run_one(ref_bag, ref_name, exp_cfg, seed, a, quiet=False):
    exp_name = exp_cfg["experiment_name"]
    run_dir = os.path.join(a.data_dir, "results", exp_cfg["variant_name"], ref_name, exp_name,
                           "seed_%04d" % seed)
    if os.path.isfile(os.path.join(run_dir, "metrics.json")) and not a.force:
        if not quiet:
            print("[run] %s/seed_%04d exists, skipping (--force to redo)" % (exp_name, seed))
        return run_dir
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)
    exp_file = os.path.join(run_dir, "experiment.yaml")
    with open(exp_file, "w") as f:
        yaml.safe_dump(exp_cfg, f, sort_keys=False)

    with rosbag.Bag(ref_bag) as b:
        duration = b.get_end_time() - b.get_start_time()
    bag = os.path.join(run_dir, "results.bag")
    t = time.time()
    rc, log = roslaunch(["mct653_bringup", "replay.launch", "reference_bag:=" + ref_bag,
                         "bag:=" + bag, "experiment:=" + exp_file, "seed:=%d" % seed,
                         "rate:=%g" % a.rate, "use_gps:=" + str(not a.no_gps).lower()],
                        run_dir, duration / a.rate * 1.5 + 120)
    if not os.path.isfile(bag):
        raise RuntimeError("no results bag (exit code %s) - see %s" % (rc, log))
    _, meta = bag_to_csv.export(bag, run_dir, a.csv_rate)
    m, ts = evaluate.run_metrics(run_dir)
    expected = ["dr_rmse_pos"] + ([] if a.no_gps else ["fused_rmse_pos"])
    missing = [k for k in expected if not (k in m and m[k] == m[k])]
    if missing:
        raise RuntimeError("estimator output missing (%s) - see %s" % (", ".join(missing), log))
    if a.plots:
        with PLOT_LOCK:
            evaluate.plot_run(run_dir, ts)
    issues = scan_logs(run_dir, log)
    meta["log_issues"] = issues
    meta["variant"] = exp_cfg["variant_name"]
    meta["replay"] = {"rate": a.rate, "wall_time_s": time.time() - t, "reference_bag": ref_bag}
    json.dump(meta, open(os.path.join(run_dir, "metadata.json"), "w"), indent=2,
              sort_keys=True, default=str)
    print("[run] %-28s seed %4d  dr RMSE %6.3f m | fused RMSE %6.3f m  NEES %5.2f | %d log issues"
          % (exp_name, seed, m.get("dr_rmse_pos", float("nan")),
             m.get("fused_rmse_pos", float("nan")), m.get("fused_nees_mean", float("nan")),
             len(issues)))
    for i in issues:
        print("    ! " + i)
    return run_dir


def cmd_run(a):
    ref_bag, ref_name = resolve_reference(a.reference, a.data_dir)
    exp = resolve_experiment(a.experiment, a.set, a.name, a.variant)
    run_one(ref_bag, ref_name, exp, a.seed, a)


def cmd_batch(a):
    ref_bag, ref_name = resolve_reference(a.reference, a.data_dir)
    exps = [resolve_experiment(e, a.set, a.name if len(a.experiments) == 1 else None, a.variant)
            for e in a.experiments]
    jobs = [(e, s) for e in exps for s in parse_seeds(a.seeds)]
    print("[batch] %d runs (%d experiments x %d seeds) on reference '%s', %d parallel"
          % (len(jobs), len(exps), len(jobs) // len(exps), ref_name, a.jobs))
    dirs, failed = [], []
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(run_one, ref_bag, ref_name, e, s, a): (e["experiment_name"], s)
                for e, s in jobs}
        for f in cf.as_completed(futs):
            try:
                dirs.append(f.result())
            except Exception as exc:     # keep going; report at the end
                failed.append((futs[f], str(exc)))
                print("[batch] FAILED %s seed %d: %s" % (futs[f][0], futs[f][1], exc))
    summary_dir = os.path.join(a.data_dir, "results", a.variant, ref_name, "summary")
    results = [evaluate.run_metrics(d) for d in sorted(dirs)]
    if not results:
        print("[batch] no successful runs - nothing to summarise")
        return 1
    with PLOT_LOCK:
        evaluate.summarize(results, summary_dir, a.plots)
    print("[batch] %d ok, %d failed. Summary -> %s" % (len(dirs), len(failed), summary_dir))
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=default_data_dir(),
                    help="output root (default: <workspace>/data or $MCT653_DATA_DIR)")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("reference", help="STAGE 1: record a Gazebo reference run")
    r.add_argument("--trajectory", default="lawnmower", help="file name in mct653_sim/config/trajectories")
    r.add_argument("--name", help="reference name (default: trajectory name)")
    r.add_argument("--gui", action="store_true", help="show the Gazebo client")
    r.add_argument("--timeout", type=float, default=3600.0, help="[s] wall-clock limit")

    for name in ("run", "batch"):
        p = sub.add_parser(name, help="STAGE 2: %s on a reference bag" %
                           ("one experiment" if name == "run" else "Monte Carlo batch"))
        p.add_argument("--reference", required=True, help="reference name or path to reference.bag")
        if name == "run":
            p.add_argument("--experiment", default="baseline", help="preset name or YAML path")
            p.add_argument("--seed", type=int, default=1)
        else:
            p.add_argument("--experiments", "--experiment", nargs="+", default=["baseline"])
            p.add_argument("--seeds", default=DEFAULT_SEEDS, help="e.g. 1-30 or 1,2,5-8")
            p.add_argument("--jobs", type=int, default=1, help="parallel runs (CPU bound)")
        p.add_argument("--variant", default="field",
                       help="noise variant merged under the preset: field (default) or ideal_lab")
        p.add_argument("--set", action="append", metavar="PARAM=VALUE",
                       help="override a parameter, e.g. sensor_noise/gps/rate=5 (repeatable)")
        p.add_argument("--name", help="experiment name for the output (default from preset)")
        p.add_argument("--rate", type=float, default=1.0, help="replay speed factor (default 1)")
        p.add_argument("--csv-rate", type=float, default=20.0, help="timeseries.csv grid rate [Hz]")
        p.add_argument("--no-gps", action="store_true", help="dead-reckoning EKF only")
        p.add_argument("--plots", action="store_true", help="write PNG plots")

    a = ap.parse_args()
    return {"reference": cmd_reference, "run": cmd_run, "batch": cmd_batch}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
