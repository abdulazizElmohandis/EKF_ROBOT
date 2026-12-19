#!/usr/bin/env python3
"""
sensor_noise: turns noise-free raw sensor streams into noisy, rate-limited
sensor streams with configurable *assumed* covariances and GPS outages.

    /sensors/raw/odom  (nav_msgs/Odometry)    -> /sensors/noisy/odom
    /sensors/raw/imu   (sensor_msgs/Imu)      -> /sensors/noisy/imu
    /sensors/raw/gps   (sensor_msgs/NavSatFix)-> /sensors/noisy/gps
                                               -> /sensors/gps/outage_status
    /experiment/start_time (std_msgs/Time, latched) : t = 0 for outage windows

All parameters: mct653_sim/config/sensor_noise.yaml (+ gps_outages.yaml),
optionally overridden by an experiment file. Every output is a deterministic
function of (input stamps/values, seed), so replaying the same reference bag
with the same seed reproduces the noisy streams bit-for-bit.
"""
import math

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Time
from tf.transformations import euler_from_quaternion, quaternion_from_euler

from mct653_sim.msg import GpsOutageStatus
from mct653_sim.noise_models import (GaussMarkov, GpsNoise, ImuNoise, OutageSchedule,
                                     RateLimiter, WheelOdometryNoise, WheelSlip,
                                     enu_offset_to_geodetic, make_rng)

# Large variance for odometry pose fields: the EKFs fuse odometry *twist* only.
POSE_UNUSED_VAR = 1.0e3


def _diag3(stds):
    return [stds[0] ** 2, 0.0, 0.0, 0.0, stds[1] ** 2, 0.0, 0.0, 0.0, stds[2] ** 2]


class SensorNoiseNode(object):

    def __init__(self):
        p = rospy.get_param("~")
        seed_override = int(rospy.get_param("~seed_override", -1))
        self.seed = seed_override if seed_override >= 0 else int(p["seed"])
        raw = rospy.get_param("/robot/raw_sensors")
        wheel_sep = float(rospy.get_param("/robot/wheel/separation"))

        self.cfg_odom, self.cfg_imu, self.cfg_gps = p["odom"], p["imu"], p["gps"]
        for name, cfg, raw_rate in (("odom", self.cfg_odom, raw["odom_rate"]),
                                    ("imu", self.cfg_imu, raw["imu_rate"]),
                                    ("gps", self.cfg_gps, raw["gps_rate"])):
            if not 0.0 < float(cfg["rate"]) <= float(raw_rate) + 1e-9:
                raise ValueError("%s.rate=%s must be in (0, raw rate %s] (see robot.yaml)"
                                 % (name, cfg["rate"], raw_rate))

        # ---- noise models: one independent stream per sensor ----
        o = self.cfg_odom
        slip = WheelSlip(make_rng(self.seed, "slip"), o["slip"]["run_std"],
                         o["slip"]["gm_std"], o["slip"]["gm_tau"])
        self.odom_model = WheelOdometryNoise(make_rng(self.seed, "odom"), wheel_sep,
                                             o["left_scale_error"], o["right_scale_error"],
                                             o["wheel_speed_noise_std"], o["scale_error_std"],
                                             slip=slip)
        i = self.cfg_imu
        self.imu_model = ImuNoise(make_rng(self.seed, "imu"), i["yaw_noise_std"], i["yaw_bias"],
                                  i["rollpitch_noise_std"], i["gyro_noise_std"],
                                  i["gyro_bias_initial_std"], i["gyro_bias_walk_std"],
                                  i["accel_noise_std"],
                                  yaw_drift=GaussMarkov(make_rng(self.seed, "yawbias"),
                                                        i["yaw_drift_std"], i["yaw_drift_tau"]))
        g = self.cfg_gps
        self.gps_model = GpsNoise(make_rng(self.seed, "gps"), g["horizontal_noise_std"],
                                  g["vertical_noise_std"], g["bias_std"], g["bias_tau"])
        self.outages = OutageSchedule(g["outages"]["windows"])
        self.outage_mode = g["outages"]["mode"]
        if self.outage_mode not in ("no_fix", "drop"):
            raise ValueError("gps.outages.mode must be 'no_fix' or 'drop'")

        self.lim = {k: RateLimiter(float(c["rate"])) for k, c in
                    (("odom", self.cfg_odom), ("imu", self.cfg_imu), ("gps", self.cfg_gps))}
        self.last_t = {"odom": None, "imu": None, "gps": None}
        self.t0 = None

        # ---- assumed (reported) covariances ----
        a = o["assumed"]
        self.odom_twist_cov = [0.0] * 36
        for k, std in ((0, a["vx_std"]), (1, a["vy_std"]), (5, a["wz_std"])):
            self.odom_twist_cov[k * 7] = std ** 2
        for k in (2, 3, 4):                    # z, roll, pitch rates: not modelled
            self.odom_twist_cov[k * 7] = POSE_UNUSED_VAR
        self.odom_pose_cov = [0.0] * 36
        for k in range(6):
            self.odom_pose_cov[k * 7] = POSE_UNUSED_VAR
        a = i["assumed"]
        self.imu_ori_cov = _diag3([a["rollpitch_std"], a["rollpitch_std"], a["yaw_std"]])
        self.imu_gyr_cov = _diag3([a["angular_velocity_std"]] * 3)
        self.imu_acc_cov = _diag3([a["linear_acceleration_std"]] * 3)
        a = g["assumed"]
        self.gps_cov = _diag3([a["horizontal_std"], a["horizontal_std"], a["vertical_std"]])

        # ---- ROS I/O ----
        self.pub_odom = rospy.Publisher("sensors/noisy/odom", Odometry, queue_size=50)
        self.pub_imu = rospy.Publisher("sensors/noisy/imu", Imu, queue_size=50)
        self.pub_gps = rospy.Publisher("sensors/noisy/gps", NavSatFix, queue_size=10)
        self.pub_outage = rospy.Publisher("sensors/gps/outage_status", GpsOutageStatus, queue_size=10)
        rospy.Subscriber("experiment/start_time", Time, self._on_start, queue_size=1)
        # Large queues + tcp_nodelay: never silently drop a raw sample during fast replay.
        rospy.Subscriber("sensors/raw/odom", Odometry, self._on_odom, queue_size=200, tcp_nodelay=True)
        rospy.Subscriber("sensors/raw/imu", Imu, self._on_imu, queue_size=200, tcp_nodelay=True)
        rospy.Subscriber("sensors/raw/gps", NavSatFix, self._on_gps, queue_size=50, tcp_nodelay=True)

        rospy.loginfo("sensor_noise: effective wheel scale errors left %+.5f right %+.5f",
                      self.odom_model.left_scale, self.odom_model.right_scale)
        rospy.set_param("~effective/left_scale_error", float(self.odom_model.left_scale))
        rospy.set_param("~effective/right_scale_error", float(self.odom_model.right_scale))
        rospy.loginfo("sensor_noise: seed=%d  rates odom/imu/gps = %.1f/%.1f/%.1f Hz  "
                      "outage windows=%s (mode=%s)", self.seed, self.cfg_odom["rate"],
                      self.cfg_imu["rate"], self.cfg_gps["rate"], self.outages.windows,
                      self.outage_mode)

    # ------------------------------------------------------------------ #
    def _dt(self, key, t):
        last = self.last_t[key]
        self.last_t[key] = t
        return 0.0 if last is None else t - last

    def _on_start(self, msg):
        if self.t0 is None:
            self.t0 = msg.data.to_sec()
            rospy.loginfo("sensor_noise: experiment start at t=%.3f s", self.t0)

    def _on_odom(self, msg):
        t = msg.header.stamp.to_sec()
        if not self.lim["odom"].accept(t):
            return
        dt = self._dt("odom", t)
        v, w = self.odom_model.corrupt(msg.twist.twist.linear.x, msg.twist.twist.angular.z, dt)
        x, y, yaw = self.odom_model.integrate(v, w, dt)

        out = Odometry()
        out.header = msg.header
        out.child_frame_id = msg.child_frame_id
        out.pose.pose.position.x, out.pose.pose.position.y = x, y
        q = quaternion_from_euler(0.0, 0.0, yaw)
        (out.pose.pose.orientation.x, out.pose.pose.orientation.y,
         out.pose.pose.orientation.z, out.pose.pose.orientation.w) = q
        out.pose.covariance = self.odom_pose_cov
        out.twist.twist.linear.x = v
        out.twist.twist.angular.z = w
        out.twist.covariance = self.odom_twist_cov
        self.pub_odom.publish(out)

    def _on_imu(self, msg):
        t = msg.header.stamp.to_sec()
        if not self.lim["imu"].accept(t):
            return
        dt = self._dt("imu", t)
        q = msg.orientation
        roll, pitch, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        gyro = (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z)
        acc = (msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z)
        roll, pitch, yaw, gyro, acc = self.imu_model.corrupt(roll, pitch, yaw, gyro, acc, dt)

        out = Imu()
        out.header = msg.header
        (out.orientation.x, out.orientation.y,
         out.orientation.z, out.orientation.w) = quaternion_from_euler(roll, pitch, yaw)
        out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z = gyro
        out.linear_acceleration.x, out.linear_acceleration.y, out.linear_acceleration.z = acc
        out.orientation_covariance = self.imu_ori_cov
        out.angular_velocity_covariance = self.imu_gyr_cov
        out.linear_acceleration_covariance = self.imu_acc_cov
        self.pub_imu.publish(out)

    def _on_gps(self, msg):
        t = msg.header.stamp.to_sec()
        if not self.lim["gps"].accept(t):
            return
        dt = self._dt("gps", t)
        # Draw the error even during an outage -> outage schedules never shift the noise.
        de, dn, du = self.gps_model.sample_enu(dt)
        t_rel = None if self.t0 is None else t - self.t0
        idx = self.outages.window_index(t_rel)

        status = GpsOutageStatus()
        status.header.stamp = msg.header.stamp
        status.header.frame_id = msg.header.frame_id
        status.outage_active = idx >= 0
        status.window_index = idx
        status.t_rel = float("nan") if t_rel is None else t_rel
        self.pub_outage.publish(status)

        out = NavSatFix()
        out.header = msg.header
        out.status.service = NavSatStatus.SERVICE_GPS
        if idx >= 0:
            if self.outage_mode == "drop":
                return
            out.status.status = NavSatStatus.STATUS_NO_FIX
            out.latitude = out.longitude = out.altitude = float("nan")
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        else:
            out.status.status = NavSatStatus.STATUS_FIX
            out.latitude, out.longitude, out.altitude = enu_offset_to_geodetic(
                msg.latitude, msg.longitude, msg.altitude, de, dn, du)
            out.position_covariance = self.gps_cov
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub_gps.publish(out)


if __name__ == "__main__":
    rospy.init_node("sensor_noise")
    try:
        SensorNoiseNode()
    except (KeyError, ValueError) as exc:
        rospy.logfatal("sensor_noise: invalid configuration: %s", exc)
        raise
    rospy.spin()
