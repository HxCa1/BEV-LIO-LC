#!/usr/bin/env python3
"""Write every /Odometry message as a TUM line, with the wall time of its arrival.

usage: record_poses.py <output dir> <true|false: loop closure>

With the loop closure, the last corrected path (key frames only) is written too.
"""
import pathlib
import sys
import time

import rospy
from nav_msgs.msg import Odometry, Path


def line(msg, pose):
    """Return one TUM line."""
    pos, rot = pose.position, pose.orientation
    return (f"{msg.header.stamp.to_sec():.9f} {pos.x:.9f} {pos.y:.9f} {pos.z:.9f} "
            f"{rot.x:.9f} {rot.y:.9f} {rot.z:.9f} {rot.w:.9f}\n")


def main():
    """Record until the node is shut down."""
    rospy.init_node("record_poses")
    out = pathlib.Path(sys.argv[1])
    paths = {}
    with open(out / "poses_tum.txt", "w") as poses, open(out / "arrivals.txt", "w") as arrivals:
        def save(msg):
            poses.write(line(msg, msg.pose.pose))
            arrivals.write(f"{msg.header.stamp.to_sec():.6f} {time.time():.6f}\n")
            poses.flush()

        rospy.Subscriber("/Odometry", Odometry, save, queue_size=None)
        if sys.argv[2] == "true":
            rospy.Subscriber("/fast_lio_sam/path_update", Path, lambda msg: paths.update(last=msg.poses))
        rospy.spin()
    if paths:
        (out / "path_corrected_tum.txt").write_text("".join(line(p, p.pose) for p in paths["last"]))


if __name__ == "__main__":
    main()
