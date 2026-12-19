#!/usr/bin/env python3
"""Offline layer vs a recorded ROS run (needs ROS env + data; skipped otherwise).

Run:  source devel/setup.bash && python3 -m unittest discover -s src/mct653_bringup/test -v
"""
import os
import sys
import unittest

import numpy as np

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RUN = os.path.join(WS, "data", "results", "ideal_lab", "lawnmower", "baseline", "seed_0002")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


@unittest.skipUnless(os.path.isfile(os.path.join(RUN, "results.bag")), "recorded ROS run absent")
class TestOfflineEqualsRos(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import rosbag
        import offline_experiment as oe
        from run_experiment import resolve_experiment
        data = os.path.join(WS, "data")
        cls.ref = oe.load_reference(data, "lawnmower")
        exp = resolve_experiment("baseline", None, None, "ideal_lab")
        cls.ev, _ = oe.noisy_streams(cls.ref, oe.full_config(exp), 2)
        with rosbag.Bag(os.path.join(RUN, "results.bag")) as b:
            cls.odom = np.array([(m.header.stamp.to_sec(), m.twist.twist.linear.x,
                                  m.twist.twist.angular.z)
                                 for _, m, _ in b.read_messages("/sensors/noisy/odom")])
            cls.imu = np.array([(m.header.stamp.to_sec(), m.angular_velocity.z)
                                for _, m, _ in b.read_messages("/sensors/noisy/imu")])
            cls.nfix = sum(1 for _, m, _ in b.read_messages("/sensors/noisy/gps"))

    def test_odom_stream_identical(self):
        mine = np.array([(e[0], e[3], e[4]) for e in self.ev if e[2] == "odom"])
        n = min(len(mine), len(self.odom))
        self.assertGreater(n, 5000)
        np.testing.assert_allclose(mine[:n], self.odom[:n], atol=1e-9)

    def test_imu_gyro_stream_identical(self):
        mine = np.array([(e[0], e[4]) for e in self.ev if e[2] == "imu"])
        n = min(len(mine), len(self.imu))
        np.testing.assert_allclose(mine[:n], self.imu[:n], atol=1e-9)

    def test_gps_fix_count_matches(self):
        self.assertAlmostEqual(sum(1 for e in self.ev if e[2] == "gps"), self.nfix, delta=2)


if __name__ == "__main__":
    unittest.main()
