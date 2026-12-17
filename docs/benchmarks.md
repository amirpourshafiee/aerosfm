# Reproducing the benchmark

The benchmark data (UAVScenes) is not in the repository and is licensed CC BY-NC-SA 4.0: evaluation only.


```bash
python benchmarks/fetch_data.py AMtown01 HKisland01 AMvalley01 --out data/
# the six later flights: AMtown02 AMtown03 HKisland02 HKisland03 AMvalley02 AMvalley03
python benchmarks/run_benchmark.py data/AMtown01 --out runs/AMtown01
python benchmarks/align_laser.py data/AMtown01      # once per flight, before eval_dense
python benchmarks/eval_dense.py data/AMtown01 runs/AMtown01/ziggurat_sfm/sparse --out runs/dense
# accuracy checks against the laser scanner, after the runs above
python benchmarks/camera_sensitivity.py data/AMtown01 runs/AMtown01
python benchmarks/lidar_pose_check.py data/AMtown01 runs/AMtown01
python benchmarks/multiview_ablation.py data/AMtown01 runs/AMtown01
python benchmarks/shadow_scale.py data/AMtown01 runs/AMtown01/ziggurat_sfm/sparse runs/dense
```

## What each script does

| Script | Purpose |
|---|---|
| `fetch_data.py` | Download deterministic UAVScenes subsets (only the frames needed) |
| `run_benchmark.py` | Compare Ziggurat SFM with stock COLMAP and named ablations against the reference poses |
| `align_laser.py` | Line up the laser scans with the photos before judging depth (once per flight) |
| `eval_dense.py` | Compare dense depth with the drone's laser |
| `lidar_pose_check.py` | Judge camera poses with the laser instead of reference poses |
| `laser_motion.py` | Check whether each flight's laser shift follows the drone's motion |
| `camera_sensitivity.py` | Dependence of the result on the lens model and GPS quality |
| `camera_residuals.py` | Patterns left in reprojection errors; how the focal length follows the optical centre |
| `distortion_centre.py` | Whether a free lens distortion centre explains the focal error on weak flights |
| `multiview_ablation.py` | What multiview subpixel refinement changes |
| `shadow_scale.py` | Whether cast shadows can measure the vertical scale |
