#!/usr/bin/env python3
"""Tests for the custom 3-state EKF (mct653_sim.ekf3). No ROS needed."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mct653_sim.ekf3 import Ekf3, wrap  # noqa: E402


def motion(x, v, w, dt):
    thm = x[2] + 0.5 * w * dt
    return np.array([x[0] + v * dt * math.cos(thm), x[1] + v * dt * math.sin(thm), x[2] + w * dt])


class TestJacobians(unittest.TestCase):
    x0, v, w, dt = np.array([1.0, -2.0, 0.7]), 0.5, 0.3, 0.05

    def numeric(self, f, z, eps=1e-6):
        J = np.zeros((3, len(z)))
        for j in range(len(z)):
            d = np.zeros(len(z)); d[j] = eps
            J[:, j] = (f(z + d) - f(z - d)) / (2 * eps)
        return J

    def test_F_matches_numeric(self):
        f = Ekf3(self.x0, [1, 1, 1], 0.0, 0.0)
        f.P = np.eye(3)
        f.predict(self.v, self.w, self.dt, 0.0, 0.0)
        F = self.numeric(lambda s: motion(s, self.v, self.w, self.dt), self.x0)
        np.testing.assert_allclose(f.P, F @ F.T, atol=1e-8)

    def test_G_matches_numeric(self):
        f = Ekf3(self.x0, [0, 0, 0], 0.0, 0.0)
        f.predict(self.v, self.w, self.dt, 0.1, 0.2)
        G = self.numeric(lambda u: motion(self.x0, u[0], u[1], self.dt), np.array([self.v, self.w]))
        np.testing.assert_allclose(f.P, G @ np.diag([0.01, 0.04]) @ G.T, atol=1e-8)


class TestUpdates(unittest.TestCase):

    def test_joseph_equals_standard_form_and_stays_symmetric_psd(self):
        f = Ekf3([0, 0, 0], [0.5, 0.4, 0.1], 1e-4, 1e-4)
        f.P[0, 1] = f.P[1, 0] = 0.05
        P = f.P.copy()
        H = np.array([[1.0, 0, 0], [0, 1.0, 0]]); R = np.eye(2) * 0.3
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        expected = (np.eye(3) - K @ H) @ P
        f.update_gps([0.2, -0.1], math.sqrt(0.3))
        np.testing.assert_allclose(f.P, expected, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(f.P) > 0))
        np.testing.assert_allclose(f.P, f.P.T, atol=1e-15)

    def test_yaw_innovation_wraps(self):
        f = Ekf3([0, 0, math.pi - 0.01], [0.1, 0.1, 0.1], 0, 0)
        nu, S, nis = f.update_yaw(-math.pi + 0.01, 0.05)
        self.assertAlmostEqual(nu, 0.02, places=9)

    def test_covariance_grows_without_gps_and_shrinks_on_fix(self):
        f = Ekf3([0, 0, 0], [1e-3] * 3, 1e-4, 1e-4)
        for _ in range(400):
            f.predict(0.5, 0.0, 0.05, 0.02, 0.05)
        grown = f.P[0, 0] + f.P[1, 1]
        self.assertGreater(grown, 2e-6)
        f.update_gps([0.0, 0.0], 1.0)
        self.assertLess(f.P[0, 0] + f.P[1, 1], grown)


class TestConsistency(unittest.TestCase):
    def test_monte_carlo_nees_and_nis_match_model(self):
        """Truth generated with exactly the noise the filter assumes -> NEES ~ 3, NIS ~ 2."""
        rng = np.random.default_rng(0)
        sv, sw, sg, sy, dt = 0.02, 0.05, 1.0, 0.02, 0.05
        nees, nis = [], []
        for _ in range(150):
            truth, f = np.zeros(3), Ekf3([0, 0, 0], [1e-8] * 3, 0.0, 0.0)   # P0 = exact start
            for k in range(1, 401):
                v, w = 0.5, 0.2 * math.sin(k * dt)
                truth = motion(truth, v + sv * rng.standard_normal(), w + sw * rng.standard_normal(), dt)
                truth[2] = wrap(truth[2])
                f.predict(v, w, dt, sv, sw)
                f.update_yaw(truth[2] + sy * rng.standard_normal(), sy)
                if k % 20 == 0:
                    z = truth[:2] + sg * rng.standard_normal(2)
                    nis.append(f.update_gps(z, sg)[2])
            e = f.x - truth; e[2] = wrap(e[2])
            nees.append(e @ np.linalg.solve(f.P, e))
        self.assertAlmostEqual(np.mean(nees), 3.0, delta=0.5)
        self.assertAlmostEqual(np.mean(nis), 2.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
