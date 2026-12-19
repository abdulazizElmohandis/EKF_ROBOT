#!/usr/bin/env python3
"""
param_snapshot: publishes the complete parameter server as JSON on a latched
std_msgs/String topic, so every recorded bag carries the exact configuration
(seed, noise, rates, outages, EKF settings, datum, trajectory) it was made with.

robot_description is replaced by its SHA-256 (the URDF itself is in git).
Waits ~delay wall-seconds first so that all nodes' parameters are loaded.
"""
import hashlib
import json
import time

import rospy
from std_msgs.msg import String


def main():
    rospy.init_node("param_snapshot")
    topic = rospy.get_param("~topic", "experiment/params")
    time.sleep(float(rospy.get_param("~delay", 2.0)))   # wall time: /clock may not run yet
    params = rospy.get_param("/")
    urdf = params.pop("robot_description", None)
    if urdf is not None:
        params["robot_description_sha256"] = hashlib.sha256(urdf.encode()).hexdigest()
    params.pop("roslaunch", None)
    pub = rospy.Publisher(topic, String, queue_size=1, latch=True)
    pub.publish(String(data=json.dumps(params, sort_keys=True, default=str)))
    rospy.loginfo("param_snapshot: published %d top-level parameters on %s",
                  len(params), rospy.resolve_name(topic))
    rospy.spin()


if __name__ == "__main__":
    main()
