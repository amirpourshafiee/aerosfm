# aerosfm

Drone video or photos in, georeferenced 3D structure out: camera poses, a sparse
model, a dense point cloud, a DSM (Digital Surface Model) and an orthophoto.

SfM below means structure from motion, GPS means Global Positioning System.

## Headline

- On real drone data, **stock COLMAP settings go badly wrong** for a camera
  whose optical centre is not in the middle of the image. On two scenes never
  used for tuning, mean pose AUC@5 is 57.9 for stock COLMAP and 89.7 for aerosfm.
- **COLMAP can get there too** once you set the right options. Against COLMAP
  tuned that way (also 89.7), aerosfm is **tied in accuracy, not better**. It
  takes 36 to 38 percent less time, has those options on by default, guards
  against a degenerate flight, and produces map products.
- This is **not** a claim against large GPU (graphics processing unit) models
  such as LoopMap, GluMap or VidMap. See [DESIGN.md](DESIGN.md).

## Results

Real drone data: 80 photos per scene from UAVScenes, 2 CPU cores, no GPU. All
settings were chosen on AMtown01 and then run once on the other two scenes.

- **AUC@k**: area under the accuracy curve of relative camera pose over all image
  pairs, up to k degrees of error. 100 is perfect.
- **ATE** (Absolute Trajectory Error): camera position error after best fit
  alignment.
- **Stock**: COLMAP 4.2 defaults. **Tuned**: COLMAP with every pair matched, the
  RADIAL lens model, the optical centre solved and GPS priors.

| Scene | Method | AUC@1 | AUC@3 | AUC@5 | Rotation | ATE | Seconds |
|---|---|---|---|---|---|---|---|
| HKisland01 (held out) | aerosfm | 56.3 | 85.4 | 91.2 | 0.41° | 0.22 m | 462 |
| | COLMAP tuned | 57.0 | 85.6 | 91.4 | 0.40° | 0.22 m | 747 |
| | COLMAP stock | 5.8 | 42.9 | 64.8 | 1.49° | 1.43 m | 832 |
| AMvalley01 (held out) | aerosfm | 50.0 | 80.7 | 88.1 | 0.43° | 0.18 m | 664 |
| | COLMAP tuned | 49.9 | 80.7 | 88.1 | 0.43° | 0.18 m | 1031 |
| | COLMAP stock | 2.6 | 28.7 | 50.9 | 1.25° | 4.63 m | 896 |
| AMtown01 (development) | aerosfm | 66.5 | 88.8 | 93.3 | 0.31° | 0.33 m | |
| | COLMAP tuned | 67.0 | 89.0 | 93.4 | 0.31° | 0.37 m | |
| | COLMAP tuned, full resolution | 68.4 | 89.5 | 93.7 | 0.28° | 0.41 m | |
| | COLMAP stock | 1.0 | 12.5 | 30.5 | 3.67° | 2.75 m | |

Read these with care:

- The reference poses are not independent ground truth. The dataset authors
  reconstructed them with DJI Terra, commercial photogrammetry software
  ([UAVScenes paper](https://arxiv.org/abs/2507.22412)).
- The GPS given to the methods is the flight log degraded to consumer quality.
- Each number is a single run. Differences under about 1 point are ties.
- 80 image subsets of three scenes from one drone and camera is a narrow test.

### Dense reconstruction against LiDAR

AMtown01, all 80 views at 640 pixels, against the drone's LiDAR (Light Detection
And Ranging) scanner, at a median range of 77 m:

| Measure | Value |
|---|---|
| Points | 4.7 million |
| Time | 12 minutes |
| LiDAR pixels that got a checked depth | 73% |
| Median depth error, after removing the overall scale offset | 0.33 m |
| Within 1% / 3% of LiDAR, same basis | 74% / 90% |
| Overall depth scale offset | +1.6% (about 1.2 m) |

The scale offset is real error, not something to ignore. Focal length is only
weakly determined by a near straight down flight.

## Install

```bash
pip install -e ".[test]"          # core: pycolmap, numpy, scipy, opencv
pip install -e ".[learned]"       # optional ALIKED + LightGlue matching
pip install -e ".[depth]"         # optional Depth Anything V2 depth prior
pip install -e ".[bench]"         # benchmark download
```

A C compiler (`gcc` with OpenMP) is needed. The C parts compile on first use.

## Use

```bash
# Video with the DJI telemetry file that sits next to it
aerosfm flight.mp4 --srt flight.srt --hfov 78 --out result/ --dense

# Folder of photos with GPS in their metadata
aerosfm photos/ --out result/ --dense
```

| Option | Meaning |
|---|---|
| `--hfov` | Horizontal field of view in degrees. **Give it if you know it.** |
| `--gps-sigma H V` | GPS accuracy in meters. For RTK (Real Time Kinematic): `0.03 0.05` |
| `--dense` | Dense cloud, DSM and orthophoto in `result/map/` |
| `--undistort` | Pinhole images and poses, the input for 3D Gaussian Splatting |
| `--learned` | Add ALIKED + LightGlue matches (did not help on the test data) |
| `--mapper global` | GLOMAP instead of incremental mapping |
| `--subpixel` | Align keypoint patches (did not help on the test data) |
| `--depth-prior` | Seed dense stereo with Depth Anything V2 (no measured gain) |

Outputs: `result/sfm/sparse/` (COLMAP model), `result/sfm/report.json` (timings,
warnings, whether the optical centre was solved), `result/map/`.

Try it with no drone:

```bash
python examples/flight_demo.py --out demo/
```

It renders a survey flight as a video plus SRT file, runs everything, and
compares the dense cloud with the true surfaces.

## How it works

1. **Frames.** Keep a video frame once the image has moved enough, choosing the
   sharpest one nearby.
2. **Pairs.** Match each image with its neighbours in time and its nearest
   neighbours by GPS on other flight lines.
3. **Features.** SIFT (Scale Invariant Feature Transform), RADIAL camera model.
4. **Mapping.** Incremental SfM that also solves for the optical centre, but only
   if the images are turned different ways. Otherwise it is not observable.
5. **Focal length guard.** If every camera points the same way, images cannot
   separate focal length from depth. The given value is held, or you get a warning.
6. **Georeference** to GPS, then a final bundle adjustment anchored to it.
7. **Dense.** PatchMatch multi view stereo in C, kept only where views agree.

## Reproduce the benchmark

```bash
python benchmarks/fetch_data.py AMtown01 HKisland01 AMvalley01 --out data/
python benchmarks/run_benchmark.py data/AMtown01 --out runs/AMtown01
python benchmarks/eval_dense.py data/AMtown01 runs/AMtown01/aerosfm/sparse --out runs/dense
```

## Tests

```bash
pytest -m "not slow"     # seconds
pytest                   # includes end to end reconstructions, several minutes
```

The tests render small scenes with exact camera and surface ground truth, so
accuracy is asserted, not eyeballed. Example:

```python
rec, report = pipeline.reconstruct(images, names, work, priors=gps, cfg=cfg)
_, cx, cy = mapping.intrinsics(rec)
assert cx == pytest.approx(true_cx, abs=5)     # pixels
```

## Limitations

- Needs overlapping photos of a textured, static scene. Water, fog and uniform
  roofs will leave holes.
- Heights follow the GPS. A GPS height error of half a meter moves the whole
  model by half a meter. Use RTK or ground control points for survey work.
- No rolling shutter model. Fast flight with a rolling shutter camera will bend.
- One camera per run.
- Dense stereo runs on the CPU. Bright, textureless roofs come out with holes.
- Tested on 80 image subsets. Nothing here has been tried on thousands of images.

## Licenses

COLMAP (BSD), LightGlue (Apache 2.0), ALIKED (BSD 3 Clause),
Depth Anything V2 Small (Apache 2.0; larger variants are non commercial).
UAVScenes benchmark data is CC BY-NC-SA 4.0: evaluation only, do not ship it.
