---
venue: IROS
year: 2025
repo: HxCa1__BEV-LIO-LC
url: https://github.com/HxCa1/BEV-LIO-LC
commit: 3c06ae4
paper: "BEV-LIO(LC): BEV Image Assisted LiDAR-Inertial Odometry with Loop Closure"
languages: C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (fetch_data.py, run_demo.sh, record_poses.py, evaluate.py, demo.launch, loop_m2dgr.yaml, livox_msgs/)
base_image: ros:noetic-ros-core-focal
gpu_required: "yes"
data: "downloaded M2DGR street_08: all LiDAR and IMU messages of the complete 492 s sequence (5.4 GB, taken by HTTP ranges from the 31.2 GB bag) and its ground truth"
demo: "bevlio_mapping with the authors' m2dgr.yaml and network on the complete street_08 sequence at 0.5x, ATE against the ground truth"
run_command: "docker build -t osrr/hxca1__bev-lio-lc:demo . && python3 docker/fetch_data.py <data> && docker run --rm --init --gpus all --user $(id -u):$(id -g) -v <data>:/data:ro -v <out>:/out osrr/hxca1__bev-lio-lc:demo"
result: partial
result_detail: "M2DGR street_08, 2 identical runs: ATE 0.228 m (paper 0.181), above the limit of 0.226 m fixed before the runs; 4909 poses for 4911 scans. With the BEV weight at 0 the ATE is 0.224 m, so the gain of the BEV part (paper: 0.231 for FAST-LIO2 to 0.181) was not seen on this sequence. Loop closure run not finished (killed at our 6 GB memory limit after 3 closures). MCD could not be downloaded (Google Drive quota)"
fixes: "paths of the authors' computer; LibTorch header edit of the README; OpenCV 4.2 built with xfeatures2d and non-free; livox_ros_driver replaced by its messages; messages built before the node; missing config/sjtu.yaml is m2dgr.yaml; plain names for NVRTC and the CUDA runtime of LibTorch"
image_size: 8.7 GB
build_minutes: 50
work_minutes: 370
date: "2026-12-26"
---

## Summary

BEV-LIO builds in Docker and runs the complete M2DGR `street_08` sequence, one of the sequences of Table I, with the released configuration and network. **The ATE is 0.228 m in two identical runs; the paper gives 0.181 m. This misses the limit fixed before the runs (0.226 m) by 2 mm.** It is about the paper's value for FAST-LIO2 (0.231 m). A control run in which the BEV residuals get weight 0 gives 0.224 m, so on this sequence, with the released settings, we did not see a gain from the BEV part.

The loop closure (BEV-LIO-LC) was not evaluated. Its table uses only MCD, whose files Google Drive refused on the day ("Quota exceeded").

## Repository

- A FAST-LIO2 / FAST-LIO-SAM fork: node `bevlio_mapping`, configs for MCD, Newer College and M2DGR. The network (REIN of BEVPlace++) is included as TorchScript, `models/gpu.pt`. Nothing was trained.
- No Docker files, no evaluation script, no reference trajectories.
- `filter/bev_scale`, the weight of the BEV residuals, is set per sequence (comments in the yaml files). `m2dgr.yaml` has 0.001, the value for `street_08`.

## Steps

1. **Data.** MCD `tuhh_02` was the first choice (Tables I and II, 5.5 GB). All eight MCD bags tried and the `tuhh_02` ground truth answered "Quota exceeded". Newer College needs a form. M2DGR is open without an account; Table I has five of its sequences. `street_08` was taken because we already had a script for it.
2. **Criterion, written before the build:** ATE RMSE <= 0.226 m (1.25 x 0.181, still below the 0.231 m of FAST-LIO2) in both of two runs, with poses for at least 99 % of the scans. Positions after a rigid SE(3) alignment, nearest stamp within 0.01 s (`evo_ape tum -a`), raw IMU pose. The paper only says "ATE (RMSE, meter)", so the alignment is our assumption.
3. **Build problems.** GTSAM's CMake file needs the unstable library; the OpenCV of Ubuntu 20.04 has no `xfeatures2d`, and the node creates SURF and SIFT objects at start, so OpenCV 4.2.0 is built with the non-free option; the node compiles before the Livox messages exist; the cuSPARSE and cuSOLVER headers are needed.
4. **Start problems.** `m2dgr.launch` loads `config/sjtu.yaml`, which is not in the repository; the image copies `m2dgr.yaml` to that name. The node then stopped at the first scan with `Error in dlopen for library libnvrtc.so.11.2`, and next `failed to open libnvrtc-builtins.so.11.8`: the LibTorch zip has these files only under hashed names. Links solve it. The first attempts, without any pose, were discarded.
5. **Runs** at 0.5x on 2 CPU cores and a Quadro P3000. The node queues scans; it was at most 5 s behind. Two scans have no pose: the node uses the first two to start.

## Result

| Run | ATE [m] | Paper [m] |
| --- | --- | --- |
| A1, released configuration | **0.228** | 0.181 |
| A2, the same | **0.228** (same trajectory, difference 0) | 0.181 |
| B, `bev_scale` 0 (information only) | 0.224 | FAST-LIO2: 0.231 |

```
[demo] poses: 4909 for 4911 scans (99.96 %), largest gap 0.199 s, 4909 paired, 318 m
[demo] ATE RMSE 0.228 m   (paper 0.181, limit 0.226)
[demo] extra: with scale 0.198 m, with the IMU -> antenna offset 0.160 m
[demo] extra: pose stamps moved by -0.1 s 0.207 m
[demo] RESULT: FAIL
```

- evo gives the same: 0.2276 m (A1, A2) and 0.2240 m (B).
- The BEV part was active in A: 134 matches per scan on average, and A and B differ by up to 0.22 m.
- The ATE depends on evaluation details that the paper does not state. With the offset from the IMU to the GNSS antenna, whose position is the ground truth, it is 0.160 m (A) and 0.154 m (B); with scale 0.198 m and 0.194 m. In every variant B is as good as A or slightly better.
- **Loop closure (information only, no paper value for M2DGR).** With `LOOP=true` and loop settings copied by us from the odometry and the MCD file, three closures were accepted. The kernel then killed the node at our limit of 6 GB, after 4462 poses (432 of 492 s). This is a limit of our run, not a crash of the code, and we give no score.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/HxCa1__BEV-LIO-LC.git
cd HxCa1__BEV-LIO-LC
docker build -t osrr/hxca1__bev-lio-lc:demo .
python3 docker/fetch_data.py <data>      # 5.4 GB, can be interrupted and run again
mkdir -p <out>
docker run --rm --init --gpus all --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out \
    osrr/hxca1__bev-lio-lc:demo          # 17 minutes; prints FAIL, as above
```

Add `-e BEV_SCALE=0` for run B and `-e LOOP=true` for the loop closure (more than 6 GB of RAM).

## Limitations / notes

- One of the 27 sequences of Table I was run, and none of Table II. One sequence does not disprove the average gain in the paper; the largest gains there are on the MCD `kth` sequences.
- **Possible cause of the difference, not tested:** `m2dgr.yaml` has `timestamp_unit: 2` (microseconds), but the point times in the bag are in seconds (-0.0995 to 0.0006). The node multiplies them by 0.001 to get milliseconds, so all are practically 0 and the scans are not corrected for motion. Unit 0 (seconds) may not be enough, because the times are negative. (Tested later, see "Test of this branch".)
- The authors may have used other settings; the paper says that the parameters "will be released later".
- An NVIDIA GPU is required: the node calls CUDA directly and has no CPU path.
- No speed comparison: the bag was played at half speed on a shared computer.
- `work_minutes` is elapsed time. About three hours of it were waiting for the shared GPU.

## Reviewer note (2026-12-26)

ATE of A1, A2 and B recomputed from the saved poses with separate code; same values. The unit factor of `timestamp_unit: 2` was checked in `preprocess.cpp`.

## Test of this branch (2026-12-26, on another computer: RTX 3090, 3 CPU cores)

Built again from upstream `main` (3c06ae4). Everything below was run after the results above were known; expectations and the rule for the time unit were written down before the runs.

**Changes in the added files since the first replication:** the demo prints each criterion, the time unit is an option (`-e TIME_UNIT=0`), the peak memory of the node is printed, the corrected path of the loop closure is recorded, all waits have a time limit, and the exit code follows the verdict. The limits are the same. `docker/shift_stamps.py` is new.

**Point times.** In `street_08` the stamp of a scan is the end of the scan, and the point times go from -0.0995 to 0.0006 s. With `timestamp_unit: 2` the node multiplies them by 0.001 and reads them as milliseconds, so 4899 of the 4911 scans get practically no motion correction. In the other 12 scans the last point time is not positive, and the node computes the times from the yaw angle instead. With unit 0 the times are right; the undistortion compares them with IMU times relative to the same stamp, which are negative too, so it works. Only the points before the first IMU message of the interval (up to about 7 ms) stay uncorrected. `docker/shift_stamps.py` writes a bag with the stamp at the start of the scan and times from 0, where this does not happen either.

**Rule fixed before the runs:** the unit "explains the difference" only if a run with BEV weight 0.001 and the right unit gives at most 0.201 m (paper + 0.02 m).

| Run | Time unit | BEV weight | ATE [m] | with scale | with the IMU -> antenna offset |
| --- | --- | --- | --- | --- | --- |
| A, released configuration (final test, fresh clone of this branch, default options) | 2 | 0.001 | **0.228** | 0.199 | 0.157 |
| B, geometry only | 2 | 0 | 0.227 | 0.196 | 0.162 |
| C | 0 | 0.001 | **0.182** | 0.142 | 0.121 |
| D, geometry only | 0 | 0 | 0.183 | 0.141 | 0.123 |
| F, geometry only, stamps at the start of the scan | 0 | 0 | 0.183 | 0.141 | 0.123 |

- **The unit explains the difference to the paper (0.181 m), by the rule above.** The demo still ends with `FAIL`, because it judges the released configuration with the limit fixed for the first replication.
- **No gain from the BEV part is seen**: A and B, and C and D, differ by 1 mm. On the first computer B was 0.224 m, so 3 to 4 mm are within the scatter between computers. The paper has 0.231 m for FAST-LIO2 and 0.181 m for BEV-LIO; our geometry-only runs give 0.227 m with unit 2 and 0.183 m with unit 0.
- B, D and F ran on the CPU, with a test copy that skips the network (with weight 0 its result is multiplied by zero). A and C ran on the GPU. A planned run E (stamps at the start, weight 0.001) was not made, because D and F agree.
- C, D and F played the bag at twice the real speed; the node queues all scans, and each run has 4909 poses. C used a test copy that also writes the matched pixels to a file.
- Every run: 4909 poses for 4911 scans. Peak memory of the node in A: 1.5 GB.

**Descriptors.** `getFAST` copies `local_feats[0, :, v, u]` with `memcpy`. The layout printed in run C: sizes [1, 128, 401, 401], strides [20582528, 160801, 401, 1], so the view has a stride of 160801 and is not contiguous. The 128 copied values have norm 1.61; the 128 channels of the pixel have norm 1, as the last layer of the network gives. So the matching compares 128 neighbouring pixels of channel 0.

One run with `.contiguous()` added in the test copy (unit 0, weight 0.001) stopped with a segmentation fault (exit code -11) after 1423 scans. The cause was not found; the matches of the last scans look normal, and none of the other complete runs stopped like this. It could not be repeated, because the GPU was not free. On these 1423 scans, compared with run C: 153 matches per scan instead of 139, distance between the matched pixels and the relative LiDAR pose 1.65 px instead of 1.87 px, ATE of this part 0.112 m in both.

**Prediction of the BEV residual.** `h_share_bev_matches` computes `pixel_last_undistorted = R * pixel_last + t` with `T_current_last` in metres. For the RANSAC matches of run C, the median distance between the current pixel and the prediction, averaged over the scans:

| Turn per scan | Scans | Formula of the code | Relative LiDAR pose, applied in metres about the sensor | No motion |
| --- | --- | --- | --- | --- |
| below 0.25 deg | 1196 | 1.5 px | 1.4 px | 1.4 px |
| 0.25 to 1 deg | 1581 | 3.0 px | 1.5 px | 1.8 px |
| 1 to 2 deg | 1212 | 7.0 px | 1.8 px | 2.5 px |
| above 2 deg | 919 | 12.2 px | 2.3 px | 3.6 px |
| all | 4908 | 5.3 px | 1.7 px | 2.2 px |

The third column uses the poses after the filter update. A corrected residual was not tested.

**Loop closure.** Not repeated with 24 GB of memory, because the GPU was not free. The only run is the one described above, which reached the limit of 6 GB.

**MCD, tried again on the same day.** For `tuhh_day_02` (LiDAR bag, 5.9 GB) a test request for the first 1 MiB worked, but the complete download answered "Google Drive - Quota exceeded". It was not tried in another way.

**Licences.** The code is GPL-2.0 and OpenCV is built with its non-free option (SURF). The built image must not be offered as a download; the Dockerfile says so.

Limits of these runs: 3 CPU cores, at most 24 GB of memory, shared RTX 3090.
