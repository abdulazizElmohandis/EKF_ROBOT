#!/usr/bin/env python3
"""Unit tests for mct653_sim (no ROS master needed).

Run:  python3 -m unittest discover -s src/mct653_sim/test -v
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mct653_sim import noise_models as nm  # noqa: E402
from mct653_sim import trajectories as tr  # noqa: E402


class TestReproducibility(unittest.TestCase):

    def test_same_seed_same_stream(self):
        a = nm.make_rng(7, "gps").standard_normal(100)
        b = nm.make_rng(7, "gps").standard_normal(100)
        np.testing.assert_array_equal(a, b)

    def test_streams_are_independent(self):
        a = nm.make_rng(7, "gps").standard_normal(2000)
        b = nm.make_rng(7, "odom").standard_normal(2000)
        self.assertFalse(np.array_equal(a, b))
        self.assertLess(abs(np.corrcoef(a, b)[0, 1]), 0.1)

    def test_different_seed_differs(self):
        a = nm.make_rng(1, "imu").standard_normal(10)
        b = nm.make_rng(2, "imu").standard_normal(10)
        self.assertFalse(np.array_equal(a, b))

    def test_common_random_numbers_across_noise_levels(self):
        """Same seed, different std -> errors are exactly proportional."""
        g1 = nm.GpsNoise(nm.make_rng(3, "gps"), 1.0, 1.0, 0.0, 60.0)
        g2 = nm.GpsNoise(nm.make_rng(3, "gps"), 2.0, 2.0, 0.0, 60.0)
        for _ in range(20):
            e1, e2 = g1.sample_enu(1.0), g2.sample_enu(1.0)
            np.testing.assert_allclose(np.multiply(e1, 2.0), e2)


class TestNoiseStatistics(unittest.TestCase):

    def test_gps_white_noise_std(self):
        g = nm.GpsNoise(nm.make_rng(0, "gps"), 1.5, 3.0, 0.0, 60.0)
        e = np.array([g.sample_enu(1.0) for _ in range(20000)])
        np.testing.assert_allclose(e.std(axis=0), [1.5, 1.5, 3.0], rtol=0.03)
        np.testing.assert_allclose(e.mean(axis=0), [0, 0, 0], atol=0.05)

    def test_gauss_markov_stationary_and_correlated(self):
        gm = nm.GaussMarkov(nm.make_rng(0, "gps"), 2.0, 10.0, size=1)
        x = np.array([gm.step(1.0)[0] for _ in range(50000)])
        self.assertAlmostEqual(x.std(), 2.0, delta=0.1)
        lag1 = np.corrcoef(x[:-1], x[1:])[0, 1]
        self.assertAlmostEqual(lag1, math.exp(-0.1), delta=0.02)

    def test_wheel_odometry_noise_propagation(self):
        sigma, b = 0.02, 0.6
        m = nm.WheelOdometryNoise(nm.make_rng(0, "odom"), b, 0.0, 0.0, sigma)
        out = np.array([m.corrupt(0.5, 0.2) for _ in range(20000)])
        self.assertAlmostEqual(out[:, 0].std(), sigma / math.sqrt(2), delta=0.001)
        self.assertAlmostEqual(out[:, 1].std(), math.sqrt(2) * sigma / b, delta=0.002)
        self.assertAlmostEqual(out[:, 0].mean(), 0.5, delta=0.001)

    def test_wheel_scale_error_is_systematic(self):
        m = nm.WheelOdometryNoise(nm.make_rng(0, "odom"), 0.6, 0.01, 0.01, 0.0)
        v, w = m.corrupt(1.0, 0.0)
        self.assertAlmostEqual(v, 1.01)
        self.assertAlmostEqual(w, 0.0)

    def test_arc_integration_closes_circle(self):
        m = nm.WheelOdometryNoise(nm.make_rng(0, "odom"), 0.6, 0.0, 0.0, 0.0)
        for _ in range(100):
            m.integrate(1.0, 2 * math.pi / 10.0, 0.1)   # one full circle in 10 s
        self.assertAlmostEqual(m.x, 0.0, places=9)
        self.assertAlmostEqual(m.y, 0.0, places=9)


class TestGeodesy(unittest.TestCase):

    def test_enu_offset_magnitude(self):
        lat0, lon0 = 29.977628787385314, 30.947833209897937
        lat, lon, _ = nm.enu_offset_to_geodetic(lat0, lon0, 0.0, 10.0, 0.0, 0.0)
        self.assertAlmostEqual(lat, lat0, places=12)
        # 10 m East at ~30 deg N: dlon ~ 10 / (6.38e6 * cos 30 deg) rad
        self.assertAlmostEqual(math.radians(lon - lon0) * 6383000 * math.cos(math.radians(lat0)),
                               10.0, delta=0.02)
        lat, lon, _ = nm.enu_offset_to_geodetic(lat0, lon0, 0.0, 0.0, 10.0, 0.0)
        self.assertAlmostEqual(lon, lon0, places=12)
        self.assertGreater(lat, lat0)


class TestTiming(unittest.TestCase):

    def test_rate_limiter_exact_divisor(self):
        lim = nm.RateLimiter(20.0)
        t = np.arange(0, 10, 0.01)          # 100 Hz input
        acc = [x for x in t if lim.accept(x)]
        self.assertEqual(len(acc), 200)
        np.testing.assert_allclose(np.diff(acc), 0.05, atol=1e-6)

    def test_rate_limiter_non_divisor_mean_rate(self):
        lim = nm.RateLimiter(30.0)
        t = np.arange(0, 100, 0.01)
        acc = [x for x in t if lim.accept(x)]
        self.assertAlmostEqual(len(acc) / 100.0, 30.0, delta=0.05)

    def test_outage_schedule(self):
        s = nm.OutageSchedule([[60, 120], [10, 20]])
        self.assertEqual(s.window_index(None), -1)
        self.assertEqual(s.window_index(5.0), -1)
        self.assertEqual(s.window_index(10.0), 0)
        self.assertEqual(s.window_index(19.99), 0)
        self.assertEqual(s.window_index(20.0), -1)
        self.assertEqual(s.window_index(90.0), 1)

    def test_outage_schedule_rejects_bad_windows(self):
        with self.assertRaises(ValueError):
            nm.OutageSchedule([[10, 5]])
        with self.assertRaises(ValueError):
            nm.OutageSchedule([[0, 10], [5, 15]])


class TestTrajectories(unittest.TestCase):

    def test_lawnmower_length_and_start(self):
        p = tr.lawnmower(30.0, 5.0, 4)
        np.testing.assert_allclose(p[0], [0, 0])
        expected = 4 * 30.0 + 3 * math.pi * 2.5
        self.assertAlmostEqual(tr.path_length(p), expected, delta=0.05)
        np.testing.assert_allclose(p[-1], [0.0, 15.0], atol=1e-9)

    def test_square_closes(self):
        p = tr.rounded_square(20.0, 2.0, laps=1)
        np.testing.assert_allclose(p[-1], [0, 0], atol=1e-9)

    def test_figure8_closes(self):
        p = tr.figure_eight(6.0, laps=1)
        np.testing.assert_allclose(p[-1], [0, 0], atol=1e-9)
        self.assertAlmostEqual(tr.path_length(p), 4 * math.pi * 6.0, delta=0.05)

    def test_pure_pursuit_kinematic_simulation(self):
        """Ideal unicycle under pure pursuit stays close to the lawnmower path."""
        path = tr.lawnmower(20.0, 5.0, 3)
        pp = tr.PurePursuit(path, 0.5, 1.0, 0.8, 0.3)
        x = y = yaw = 0.0
        dt, max_err = 0.02, 0.0
        for _ in range(int(400 / dt)):
            v, w, done = pp.compute(x, y, yaw)
            if done:
                break
            x += v * dt * math.cos(yaw)
            y += v * dt * math.sin(yaw)
            yaw += w * dt
            max_err = max(max_err, np.min(np.hypot(path[:, 0] - x, path[:, 1] - y)))
        self.assertTrue(done)
        self.assertLess(max_err, 0.25)


if __name__ == "__main__":
    unittest.main()
