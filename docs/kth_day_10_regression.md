# KTH day 10: regression check for descriptor and BEV residual fixes

The full `kth_day_10_os1_64.bag` and `kth_day_10_vn200.bag` were tested locally. Ground truth was the dataset-provided `pose_inW.csv`, converted to TUM without changing numeric values. Its Body frame is the VN200 IMU frame.

The upstream baseline was freshly cloned from https://github.com/HxCa1/BEV-LIO-LC at `3c06ae4e183d97ad6ff5b114e1f7deefb361fd35`. The corrected run includes the descriptor continuity fix and the BEV prediction/residual/Jacobian correction. The M2DGR configuration change is not exercised by this KTH run.

Both runs used the same compiler, libraries, model, input bags and runtime parameters: loop closure disabled; `/vn200/imu`; point timestamp unit 3 (nanoseconds); BEV scale 0.0005; existing LiDAR/IMU time offset -0.1 s; maximum iterations 5; surface/map leaf sizes 0.2 m. The BEV scale follows the KTH_10 comment in the released configuration; its literal file default is 0.00001. PCD accumulation and visualization publishers were disabled. Playback paused as needed to let the node process queued scans.

| Version | ATE RMSE, original timestamps (m) | ATE RMSE, evaluation offset -0.1 s (m) | Output poses / scans | Status |
| --- | ---: | ---: | ---: | --- |
| Upstream 3c06ae4 | 0.367618 | 0.343711 | 6153 / 6155 | Completed, no crash |
| Descriptor + BEV fixes | 0.365913 | 0.344787 | 6153 / 6155 | Completed, no crash |

Evaluation: `evo_ape tum gt.tum estimated.tum -a --t_max_diff 0.02`; SE(3) alignment without scale correction. Each evaluation associates all 6,140 ground truth poses. The second column of metrics additionally uses `--t_offset -0.1`; this shifts only the evaluation timestamp association, not the estimated poses. It is not a GNSS lever-arm correction. Neither run applies a GNSS lever-arm correction.

The evaluation offset is reported separately because the MCD Ouster header denotes scan end, whereas the released pipeline adds approximately one scan duration to that header in its output timestamp. The existing estimator synchronization configuration was retained in both runs.

Both variants were built with ROS Noetic, GCC 9.4, LibTorch 2.7.1+cu118 and CUDA 11.8. The isolated build copies correct the obsolete message generation dependency target from `fast_lio_generate_messages_cpp` to `bev_lio_lc_generate_messages_cpp`. That build-only adjustment is common to both runs.

The paper reports 0.367 m for BEV-LIO on this sequence; this is included for reference without inferring the original paper's timestamp association settings.

This is one run per version on one sequence, with the descriptor and BEV residual fixes applied together. `street_08`, loop closure and the remaining paper sequences were not rerun in this check.
