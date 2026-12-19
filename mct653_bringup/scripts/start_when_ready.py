#!/usr/bin/env python3
"""
start_when_ready: synchronized experiment start.

The clock source (Gazebo or rosbag play) is started PAUSED. This node waits
until every node listed in ~wait_for_nodes is up (its ~get_loggers service is
advertised), optionally until a Gazebo model exists, lets them settle, and only
then starts simulation time:

  ~mode: gazebo  -> /gazebo/unpause_physics      (std_srvs/Empty)
  ~mode: rosbag  -> /<player>/pause_playback(false) (std_srvs/SetBool)

Gazebo publishes no /clock while paused, so in gazebo mode this node "primes"
the clock with a minimal valid time (1 ns) until physics is unpaused. Every
node therefore initialises with valid simulation time (no "no clock published"
waits) and the recorder is subscribed before t = 0, so reference bags start at
t ~ 0.001 s.

Why: robot_localization (and any timer-driven node) warns "Failed to meet
update rate" when sim time jumps or runs while it is still initialising, and
nodes that start late would miss the first measurements. Starting time only
when everyone is listening removes both problems and makes every run see the
same data from the very first sample.
"""
import threading
import time

import rosgraph
import rospy
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Empty, SetBool


class ClockPrimer(object):
    """Publishes /clock = 1 ns at 20 Hz (wall) until stopped."""

    def __init__(self):
        self._pub = rospy.Publisher("/clock", Clock, queue_size=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        msg = Clock(clock=rospy.Time(0, 1))
        while not self._stop.is_set() and not rospy.is_shutdown():
            self._pub.publish(msg)
            self._stop.wait(0.05)

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._pub.unregister()


def wait_service(name, timeout):
    t_end = time.time() + timeout
    while not rospy.is_shutdown():
        try:
            rospy.wait_for_service(name, timeout=1.0)
            return True
        except rospy.ROSException:
            if time.time() > t_end:
                return False
    return False


def main():
    rospy.init_node("start_when_ready")
    mode = rospy.get_param("~mode")
    nodes = rospy.get_param("~wait_for_nodes", [])
    model = rospy.get_param("~wait_for_model", "")
    settle = float(rospy.get_param("~settle_time", 1.0))
    timeout = float(rospy.get_param("~timeout", 120.0))
    primer = ClockPrimer() if mode == "gazebo" else None

    for n in nodes:
        name = rosgraph.names.ns_join(rosgraph.names.make_global_ns(n), "get_loggers")
        if not wait_service(name, timeout):
            rospy.logfatal("start_when_ready: node %s did not come up within %.0f s", n, timeout)
            rospy.signal_shutdown("startup failed")
            return
    if model:
        # get_world_properties (not get_model_state, which logs an ERROR per miss)
        from gazebo_msgs.srv import GetWorldProperties
        wait_service("/gazebo/get_world_properties", timeout)
        world = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
        t_end = time.time() + timeout
        while not rospy.is_shutdown() and model not in world().model_names:
            if time.time() > t_end:
                rospy.logfatal("start_when_ready: model %s never spawned", model)
                rospy.signal_shutdown("startup failed")
                return
            time.sleep(0.2)
    time.sleep(settle)   # wall time: the clock is still stopped

    if mode == "gazebo":
        wait_service("/gazebo/unpause_physics", timeout)
        primer.stop()   # Gazebo's own /clock (>= 1 ms) takes over: time only moves forward
        rospy.ServiceProxy("/gazebo/unpause_physics", Empty)()
    elif mode == "rosbag":
        srv = rospy.get_param("~pause_service", "/player/pause_playback")
        wait_service(srv, timeout)
        rospy.ServiceProxy(srv, SetBool)(False)
    else:
        raise ValueError("~mode must be 'gazebo' or 'rosbag'")
    rospy.loginfo("start_when_ready: %d nodes ready -> simulation time started (%s)", len(nodes), mode)


if __name__ == "__main__":
    main()
