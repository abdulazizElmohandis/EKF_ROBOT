#!/usr/bin/env python3
"""
path_visualizer: accumulates odometry streams into nav_msgs/Path for RViz.

Purely for visualisation; it is never part of the recorded experiment data.

Each entry of ~sources is {topic, path_topic, frame_override}. frame_override
re-labels the path frame: the dead-reckoning EKF estimates in "odom", which
coincides with "map" at t = 0 by construction (both start at the spawn pose),
so drawing it in "map" shows the true dead-reckoning drift instead of hiding
it behind the GPS-corrected map->odom transform.
"""
import math

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path


class Source(object):
    def __init__(self, cfg, min_distance, max_poses):
        self.path = Path()
        self.frame_override = cfg.get("frame_override", "")
        self.min_d = min_distance
        self.max_poses = max_poses
        self.pub = rospy.Publisher(cfg["path_topic"], Path, queue_size=1)
        rospy.Subscriber(cfg["topic"], Odometry, self._cb, queue_size=10)

    def _cb(self, msg):
        frame = self.frame_override or msg.header.frame_id
        p = msg.pose.pose.position
        if self.path.poses:
            q = self.path.poses[-1].pose.position
            if math.hypot(p.x - q.x, p.y - q.y) < self.min_d:
                return
        ps = PoseStamped()
        ps.header.stamp = msg.header.stamp
        ps.header.frame_id = frame
        ps.pose = msg.pose.pose
        self.path.header.frame_id = frame
        self.path.header.stamp = msg.header.stamp
        self.path.poses.append(ps)
        if len(self.path.poses) > self.max_poses:
            del self.path.poses[0]

    def publish(self):
        if self.path.poses:
            self.pub.publish(self.path)


def main():
    rospy.init_node("path_visualizer")
    min_d = float(rospy.get_param("~min_distance", 0.05))
    max_poses = int(rospy.get_param("~max_poses", 20000))
    sources = [Source(c, min_d, max_poses) for c in rospy.get_param("~sources")]
    rate = rospy.Rate(float(rospy.get_param("~publish_rate", 2.0)))
    while not rospy.is_shutdown():
        for s in sources:
            s.publish()
        try:
            rate.sleep()
        except rospy.ROSTimeMovedBackwardsException:
            pass


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
