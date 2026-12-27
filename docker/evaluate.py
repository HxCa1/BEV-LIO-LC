#!/usr/bin/env python3
"""Absolute trajectory error of a BEV-LIO run on M2DGR street_08.

usage: evaluate.py <ground truth> <output dir of the run>

The verdict uses the RMSE of the positions after a rigid alignment, with pairs of nearest
stamps within 0.01 s (the same as `evo_ape tum -a`).
"""
import pathlib
import sys

import numpy as np

SCANS = 4911            # /velodyne_points messages in street_08
PAPER = 0.181           # Table I, BEV-LIO, street_08 (FAST-LIO2: 0.231)
LIMIT = 0.226           # 1.25 times the paper
MIN_COVERAGE = 0.99
ANTENNA = np.array([0.174, 0.005, 0.906])   # IMU -> GNSS antenna [m], M2DGR calibration file


def rmse(truth, estimate, with_scale=False):
    """RMSE after the best rigid (or similarity) alignment of the estimate (Umeyama)."""
    a, b = estimate - estimate.mean(0), truth - truth.mean(0)
    u, sing, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    scale = (sing * sign).sum() / (a ** 2).sum() if with_scale else 1.0
    return np.sqrt(((scale * a @ (u * sign @ vt).T - b) ** 2).sum(1).mean())


def lever(quat, offset):
    """Rotate a body-frame offset by x, y, z, w quaternions."""
    q = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    t = 2 * np.cross(q[:, :3], offset)
    return offset + q[:, 3:] * t + np.cross(q[:, :3], t)


def pairs(truth, time):
    """Index of the nearest ground-truth stamp for each time, and which are within 0.01 s."""
    right = np.clip(np.searchsorted(truth[:, 0], time), 1, len(truth) - 1)
    near = right - (time - truth[right - 1, 0] < truth[right, 0] - time)
    return near, np.abs(truth[near, 0] - time) <= 0.01


def main():
    """Evaluate one run and print the result line."""
    out = pathlib.Path(sys.argv[2])
    truth, est = np.loadtxt(sys.argv[1]), np.loadtxt(out / "poses_tum.txt")
    near, good = pairs(truth, est[:, 0])
    gt, pos = truth[near[good], 1:4], est[good, 1:4]
    coverage = len(est) / SCANS
    length = np.linalg.norm(np.diff(gt[::10], axis=0), axis=1).sum()
    print(f"[demo] poses: {len(est)} for {SCANS} scans ({100 * coverage:.2f} %), largest gap "
          f"{np.diff(est[:, 0]).max():.3f} s, {good.sum()} paired, {length:.0f} m")
    ate = rmse(gt, pos)
    print(f"[demo] ATE RMSE {ate:.3f} m   (paper {PAPER}, limit {LIMIT})")
    print(f"[demo] extra: with scale {rmse(gt, pos, True):.3f} m, with the IMU -> antenna offset "
          f"{rmse(gt, pos + lever(est[good, 4:8], ANTENNA)):.3f} m")
    late, fine = pairs(truth, est[:, 0] - 0.1)
    print(f"[demo] extra: pose stamps moved by -0.1 s {rmse(truth[late[fine], 1:4], est[fine, 1:4]):.3f} m")
    corrected = out / "path_corrected_tum.txt"
    if corrected.exists():
        keys = np.loadtxt(corrected, ndmin=2)
        near, fine = pairs(truth, keys[:, 0])
        print(f"[demo] extra: corrected path, {fine.sum()} key frames: "
              f"{rmse(truth[near[fine], 1:4], keys[fine, 1:4]):.3f} m")
    checks = {f"poses for at least {100 * MIN_COVERAGE:.0f} % of the scans": coverage >= MIN_COVERAGE,
              f"ATE at most {LIMIT} m": ate <= LIMIT}
    for name, passed in checks.items():
        print(f"[demo] criterion: {name}: {'PASS' if passed else 'FAIL'}")
    print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
