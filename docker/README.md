# Docker demo

The current demo defaults to `TIME_UNIT=0` (seconds), matching the corrected M2DGR configuration. Set `-e TIME_UNIT=2` explicitly to select the time unit used in the original release.

```bash
docker build -t bevlio-demo .
python3 docker/fetch_data.py "$PWD/data"
mkdir -p out
docker run --rm --init --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data":/data:ro -v "$PWD/out":/out bevlio-demo
```

Optional environment variables include `BEV_SCALE` (default `0.001`), `RATE` (default `0.5`), and `LOOP` (default `false`). The evaluator retains the original contributor's criteria and reports both the uncorrected IMU trajectory error and an additional IMU-to-GNSS-antenna lever-arm result.

[REPLICATION_LOG.md](REPLICATION_LOG.md) preserves the contributor's historical measurements of commit `3c06ae4`. Those measurements precede the descriptor and BEV residual fixes. Selecting `TIME_UNIT=2` on the current code does not by itself recreate that historical revision. `street_08` has not yet been rerun with the current fixes, so the historical scores must not be presented as validation of the current code.

The full KTH day 10 LIO check before and after the fixes is recorded in [the regression note](../docs/kth_day_10_regression.md).
