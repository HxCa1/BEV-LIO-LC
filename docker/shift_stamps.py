#!/usr/bin/env python3
"""Rewrite a bag so that each scan has its stamp at the START and point times counted from there (seconds).

usage: shift_stamps.py <in.bag> <out.bag>

M2DGR stamps a Velodyne scan at its end and gives negative point times. The points are not moved in time:
only the zero of the times changes.
"""
import sys

import numpy as np
import rosbag
import rospy


def main():
    """Copy the bag and change the scans."""
    with rosbag.Bag(sys.argv[1]) as src, rosbag.Bag(sys.argv[2], "w") as dst:
        for topic, msg, received in src.read_messages():
            if topic == "/velodyne_points":
                offset = next(f.offset for f in msg.fields if f.name == "time")
                data = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step).copy()
                times = data[:, offset:offset + 4].copy().view(np.float32)[:, 0]
                first = float(times.min())
                data[:, offset:offset + 4] = (times - first).astype(np.float32).reshape(-1, 1).view(np.uint8)
                msg.data = data.tobytes()
                msg.header.stamp = msg.header.stamp + rospy.Duration.from_sec(first)
            dst.write(topic, msg, received)


if __name__ == "__main__":
    main()
