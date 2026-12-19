#!/usr/bin/env python3
"""
trajectory_follower: drives the robot along a repeatable reference trajectory.

Modes (config/trajectories/*.yaml):
  * closed-loop (lawnmower | square | figure8 | waypoints): pure pursuit on
    /ground_truth/odom. The driven path does not depend on sensor noise or on
    the estimator under test.
  * open_loop: a timed list of (v, w, duration) segments on simulation time.

Experiment timeline (all simulation time):
  ground truth received -> wait start_delay -> publish /experiment/start_time
  (latched; t_rel = 0 for GPS outage windows) -> drive -> stop ->
  publish /experiment/done (latched) -> hold for post_done_duration -> exit.
With exit_on_done and required="true" in the launch file, finishing the
trajectory cleanly ends the whole run (and closes the rosbag).
"""
import math

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Time
from tf.transformations import euler_from_quaternion

from mct653_sim.trajectories import PurePursuit, build_path, path_length


def _open_loop_path(segments, x=0.0, y=0.0, yaw=0.0, dt=0.05):
    """Nominal (ideal unicycle) path of an open-loop segment list, for display."""
    pts = [(x, y)]
    for v, w, dur in segments:
        for _ in range(int(round(dur / dt))):
            x += v * dt * math.cos(yaw)
            y += v * dt * math.sin(yaw)
            yaw += w * dt
            pts.append((x, y))
    return np.asarray(pts)


class TrajectoryFollower(object):

    def __init__(self):
        self.cfg = rospy.get_param("~")
        self.kind = self.cfg["type"]
        self.rate = float(self.cfg["control_rate"])
        self.gt = None

        self.pub_cmd = rospy.Publisher("cmd_vel", Twist, queue_size=1)
        self.pub_start = rospy.Publisher("experiment/start_time", Time, queue_size=1, latch=True)
        self.pub_done = rospy.Publisher("experiment/done", Time, queue_size=1, latch=True)
        self.pub_path = rospy.Publisher("trajectory/reference_path", Path, queue_size=1, latch=True)
        rospy.Subscriber("ground_truth/odom", Odometry, self._on_gt, queue_size=1)

        if self.kind == "open_loop":
            self.segments = [tuple(map(float, s)) for s in self.cfg["open_loop"]["segments"]]
            path = _open_loop_path(self.segments)
            self.tracker = None
            duration = sum(s[2] for s in self.segments)
            rospy.loginfo("trajectory: open_loop, %d segments, %.1f s", len(self.segments), duration)
        else:
            path = build_path(self.cfg)
            c = self.cfg["controller"]
            self.tracker = PurePursuit(path, c["speed"], c["lookahead"], c["max_angular_speed"],
                                       c["goal_tolerance"])
            rospy.loginfo("trajectory: %s, length %.1f m (~%.0f s at %.2f m/s)", self.kind,
                          path_length(path), path_length(path) / c["speed"], c["speed"])
        self._publish_path(path)

    def _on_gt(self, msg):
        self.gt = msg

    def _publish_path(self, path):
        msg = Path()
        msg.header.frame_id = "map"
        for x, y in path[::4]:
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.pub_path.publish(msg)

    def _gt_pose(self):
        p = self.gt.pose.pose
        q = p.orientation
        return p.position.x, p.position.y, euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

    def _send(self, v, w):
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, w
        self.pub_cmd.publish(cmd)

    def run(self):
        while not rospy.is_shutdown() and (self.gt is None or rospy.Time.now().is_zero()):
            rospy.sleep(0.1)
        if rospy.is_shutdown():
            return
        rospy.sleep(float(self.cfg["start_delay"]))
        t_start = rospy.Time.now()
        self.pub_start.publish(Time(data=t_start))
        rospy.loginfo("trajectory: experiment started at t=%.3f s", t_start.to_sec())

        rate = rospy.Rate(self.rate)
        while not rospy.is_shutdown():
            if self.tracker is None:
                elapsed = (rospy.Time.now() - t_start).to_sec()
                v = w = 0.0
                done = True
                for sv, sw, dur in self.segments:
                    if elapsed < dur:
                        v, w, done = sv, sw, False
                        break
                    elapsed -= dur
            else:
                v, w, done = self.tracker.compute(*self._gt_pose())
            if done:
                break
            self._send(v, w)
            rate.sleep()

        self._send(0.0, 0.0)
        t_done = rospy.Time.now()
        self.pub_done.publish(Time(data=t_done))
        rospy.loginfo("trajectory: done after %.1f s", (t_done - t_start).to_sec())
        hold_until = t_done + rospy.Duration(float(self.cfg["post_done_duration"]))
        while not rospy.is_shutdown() and rospy.Time.now() < hold_until:
            self._send(0.0, 0.0)
            rate.sleep()
        if self.cfg["exit_on_done"]:
            rospy.signal_shutdown("trajectory finished")


if __name__ == "__main__":
    rospy.init_node("trajectory_follower")
    try:
        TrajectoryFollower().run()
    except rospy.ROSInterruptException:
        pass
