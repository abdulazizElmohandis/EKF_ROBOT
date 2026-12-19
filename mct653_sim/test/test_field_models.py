#!/usr/bin/env python3
"""Tests for the 'field' realism models (wheel slip, magnetometer yaw drift).

Run:  python3 -m unittest discover -s src/mct653_sim/test -v
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mct653_sim import noise_models as nm  # noqa: E402

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LEGACY_BAG = os.path.join(WS, "data", "results", "ideal_lab", "lawnmower", "baseline",
                          "seed_0002", "results.bag")


def odom_run(seed, slip_cfg, n=400, dt=0.05):
    slip = nm.WheelSlip(nm.make_rng(seed, "slip"), *slip_cfg)
    m = nm.WheelOdometryNoise(nm.make_rng(seed, "odom"), 0.6, 0.0, 0.0, 0.02, 0.01, slip=slip)
    return np.array([m.corrupt(0.5, 0.1, dt) for _ in range(n)])


class TestWheelSlip(unittest.TestCase):

    def test_gm_part_stationary_std_and_correlation(self):
        s = nm.WheelSlip(nm.make_rng(1, "slip"), 0.0, 0.03, 8.0)
        v = np.array([s.step(0.05) for _ in range(40000)])
        self.assertAlmostEqual(v[:, 0].std(), 0.03, delta=0.006)
        r = lambda lag: np.corrcoef(v[:-lag, 0], v[lag:, 0])[0, 1]
        self.assertAlmostEqual(r(160), math.exp(-8.0 / 8.0), delta=0.12)   # lag = 1 tau

    def test_run_component_is_constant_and_varies_with_seed(self):
        a = nm.WheelSlip(nm.make_rng(1, "slip"), 0.02, 0.0, 8.0)
        b = nm.WheelSlip(nm.make_rng(2, "slip"), 0.02, 0.0, 8.0)
        va = np.array([a.step(0.05) for _ in range(50)])
        self.assertTrue(np.allclose(va, va[0]))                  # constant within a run
        self.assertFalse(np.allclose(va[0], b.step(0.05)))       # differs across seeds
        runs = np.array([nm.WheelSlip(nm.make_rng(s, "slip"), 0.02, 0.0, 8.0).run
                         for s in range(2000)])
        self.assertAlmostEqual(runs.std(), 0.02, delta=0.002)

    def test_seed_reproducible_bit_identical(self):
        self.assertTrue(np.array_equal(odom_run(5, (0.02, 0.03, 8.0)), odom_run(5, (0.02, 0.03, 8.0))))
        self.assertFalse(np.array_equal(odom_run(5, (0.02, 0.03, 8.0)), odom_run(6, (0.02, 0.03, 8.0))))

    def test_zero_slip_is_bit_identical_to_old_model(self):
        """slip=0 must reproduce the pre-field odometry exactly (ideal_lab)."""
        old = nm.WheelOdometryNoise(nm.make_rng(7, "odom"), 0.6, 0.0, 0.0, 0.02, 0.01)
        ref = np.array([old.corrupt(0.5, 0.1) for _ in range(400)])
        self.assertTrue(np.array_equal(ref, odom_run(7, (0.0, 0.0, 8.0))))

    def test_slip_stream_independent_of_odom_noise(self):
        """Changing slip levels must not change the white odom noise draws."""
        a, b = odom_run(3, (0.0, 0.0, 8.0)), odom_run(3, (0.02, 0.03, 8.0))
        self.assertFalse(np.allclose(a, b))
        # same random draws underneath: difference is smooth (slip only), not white
        d = (b - a)[:, 0]
        self.assertLess(np.std(np.diff(d)), 0.5 * np.std(d) + 1e-9)

    def test_slip_scales_speed_by_one_minus_s(self):
        slip = nm.WheelSlip(nm.make_rng(0, "slip"), 0.05, 0.0, 8.0)
        m = nm.WheelOdometryNoise(nm.make_rng(0, "odom"), 0.6, 0.0, 0.0, 0.0, 0.0, slip=slip)
        v, _ = m.corrupt(1.0, 0.0, 0.05)
        self.assertAlmostEqual(v, 1.0 - 0.5 * (slip.value[0] + slip.value[1]), places=12)


class TestYawDrift(unittest.TestCase):

    def make(self, seed, std):
        return nm.ImuNoise(nm.make_rng(seed, "imu"), 0.0175, 0.0, 0.0035, 0.005, 0.0, 0.0, 0.05,
                           yaw_drift=nm.GaussMarkov(nm.make_rng(seed, "yawbias"), std, 120.0))

    def yaw_err(self, m, n):
        return np.array([nm.wrap_angle(m.corrupt(0, 0, 0.3, (0, 0, 0), (0, 0, 0), 0.02)[2] - 0.3)
                         for _ in range(n)])

    def test_drift_adds_slow_bias_on_top_of_white_noise(self):
        e = self.yaw_err(self.make(2, 0.0524), 60000)
        self.assertGreater(e.std(), 0.0175 * 1.5)                 # extra low-frequency error
        e0 = self.yaw_err(self.make(2, 0.0), 20000)
        self.assertAlmostEqual(e0.std(), 0.0175, delta=0.001)

    def test_zero_drift_matches_old_imu_exactly(self):
        old = nm.ImuNoise(nm.make_rng(4, "imu"), 0.0175, 0.0, 0.0035, 0.005, 0.0, 0.0, 0.05)
        new = self.make(4, 0.0)
        for _ in range(200):
            a = old.corrupt(0, 0, 0.3, (0, 0, 0.1), (0, 0, 9.8), 0.02)
            b = new.corrupt(0, 0, 0.3, (0, 0, 0.1), (0, 0, 9.8), 0.02)
            self.assertEqual(a[2], b[2])
            self.assertTrue(np.array_equal(a[3], b[3]))


class TestConfigFiles(unittest.TestCase):
    """Every shipped YAML must parse; the variants/presets must only override known keys."""

    def test_configs_parse_and_overrides_are_known_keys(self):
        import glob
        import yaml
        src = os.path.join(WS, "src")
        for f in glob.glob(os.path.join(src, "*", "config", "**", "*.yaml"), recursive=True):
            yaml.safe_load(open(f))                                   # must not raise
        base = yaml.safe_load(open(os.path.join(src, "mct653_sim", "config", "sensor_noise.yaml")))
        base["gps"]["outages"] = yaml.safe_load(
            open(os.path.join(src, "mct653_sim", "config", "gps_outages.yaml")))

        def check(over, ref, where):
            for k, v in over.items():
                self.assertIn(k, ref, "%s: unknown key %s" % (where, k))
                if isinstance(v, dict) and isinstance(ref[k], dict):
                    check(v, ref[k], where + "/" + k)

        files = glob.glob(os.path.join(src, "mct653_bringup", "config", "experiments", "*.yaml")) + \
            glob.glob(os.path.join(src, "mct653_bringup", "config", "variants", "*.yaml"))
        for f in files:
            check(yaml.safe_load(open(f)).get("sensor_noise", {}), base, os.path.basename(f))
        for k in ("slip", "assumed"):
            self.assertIn(k, base["odom"])
        self.assertIn("yaw_drift_std", base["imu"])


@unittest.skipUnless(os.path.isfile(LEGACY_BAG), "legacy ideal_lab results.bag not present")
class TestIdealLabRegression(unittest.TestCase):
    """Replaying the recorded RAW odometry through the new code with the ideal_lab
    config reproduces the legacy NOISY odometry stream bit for bit."""

    def test_noisy_odom_identical_to_legacy_run(self):
        import rosbag
        seed, dt_ok = 2, 1e-9
        lim = nm.RateLimiter(20.0)
        m = nm.WheelOdometryNoise(nm.make_rng(seed, "odom"), 0.6, 0.0, 0.0, 0.02, 0.01,
                                  slip=nm.WheelSlip(nm.make_rng(seed, "slip"), 0.0, 0.0, 8.0))
        raw, last = [], None
        with rosbag.Bag(LEGACY_BAG) as bag:
            noisy = [(msg.twist.twist.linear.x, msg.twist.twist.angular.z)
                     for _, msg, _ in bag.read_messages("/sensors/noisy/odom")]
            for _, msg, _ in bag.read_messages("/sensors/raw/odom"):
                t = msg.header.stamp.to_sec()
                if not lim.accept(t):
                    continue
                dt = 0.0 if last is None else t - last
                last = t
                raw.append(m.corrupt(msg.twist.twist.linear.x, msg.twist.twist.angular.z, dt))
        n = min(len(raw), len(noisy))
        self.assertGreater(n, 5000)
        self.assertLess(np.max(np.abs(np.array(raw[:n]) - np.array(noisy[:n]))), dt_ok)


if __name__ == "__main__":
    unittest.main()
