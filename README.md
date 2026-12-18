# Ziggurat SFM

Ziggurat SFM (SFM is short for structure from motion) turns drone photos or video into a 3D model: camera poses, a dense point cloud, a surface mesh,
a Digital Surface Model (DSM), an orthophoto, and a single page 3D viewer. CPU only, built on
COLMAP (through pycolmap) with a custom dense stage written in C.

**[Live viewer demo](https://amirpourshafiee.github.io/ziggurat-sfm/)** (runs in the browser; press V for first person walk mode).

[![The Ziggurat SFM viewer: AMtown01 reconstruction, orthophoto on the surface mesh, cameras and flight path](docs/demo/preview.jpg)](https://amirpourshafiee.github.io/ziggurat-sfm/)

[![First person walk mode with the minimap](docs/demo/preview_walk.jpg)](https://amirpourshafiee.github.io/ziggurat-sfm/demo/)

SfM means structure from motion, GPS Global Positioning System, MVS multi-view stereo.
Status: working research prototype.

## Quick start

You need Python 3.10 or newer and a C compiler. On a Mac run `xcode-select --install`, and
`brew install gcc` if you want the faster multi-thread build.

```bash
git clone https://github.com/amirpourshafiee/ziggurat-sfm && cd ziggurat-sfm
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

ziggurat-sfm-run photos/                # folder of aerial photos in, viewer opens when done
ziggurat-sfm-run photos/ --quick        # sparse model only, a few minutes
```

Results go next to the folder as `photos_ziggurat_sfm/`. Open `photos_ziggurat_sfm/viewer.html` any time;
it is one file and needs no server. Photos with GPS in their EXIF data get real scale and north.
A full run takes tens of minutes for 80 photos on 2 cores. No drone photos handy:
`python examples/flight_demo.py --out demo/` renders a synthetic flight and runs everything.

## What you get

| Output | Where |
|---|---|
| Camera poses and sparse model (COLMAP format) | `sfm/sparse/` |
| Solved camera, timings, warnings | `sfm/camera.json`, `sfm/report.json` |
| Dense point cloud, DSM, orthophoto | `map/` (with `--dense`, the default in `ziggurat-sfm-run`) |
| Interactive 3D viewer | `viewer.html` |

## The 3D viewer

A surface mesh with photo texture, a north-up map view like a web map, the sparse SIFT points
(Scale Invariant Feature Transform) with per-photo keypoints, camera frustums, and a measure
tool. Details, options and limits: [docs/viewer.md](docs/viewer.md).

## How it works

Frames or photos are paired by time and GPS neighbours, matched with SIFT, and mapped with an
incremental SfM that also solves the optical centre when the data can observe it. A focal-length
guard warns when it cannot. The model is georeferenced to GPS, then dense PatchMatch MVS in C
builds depth maps that are cross-checked, filtered and fused. Step by step: [docs/usage.md](docs/usage.md#how-it-works).

## Results at a glance

Real drone data (UAVScenes, 80 photos per scene, 2 CPU cores, no GPU). Every number is one run.

- **Stock COLMAP settings go badly wrong** for a camera whose optical centre is off the image
  middle: mean pose AUC@5 (area under the accuracy curve up to 5 degrees) is 57.9 on two
  scenes never used for tuning, against 89.7 for Ziggurat SFM.
- **COLMAP can get there too** once tuned (also 89.7). Ziggurat SFM is **tied in accuracy, not
  better**. It takes 36 to 38 percent less time, has those options on by default, guards against a
  degenerate flight, and produces the map products.
- **The drone's laser scanner agrees**: stock COLMAP's ground is 9 to 26 percent too far
  away; Ziggurat SFM is within 1.7 percent on the worst scene and 0.4 percent on the others.
- **Weak point: focal length over flat ground.** The three flat-town flights come out 1.7 to
  1.9 percent too deep. The pipeline warns, and reusing a calibration from a hilly flight fixes it.
- The reference poses are not independent ground truth, so small score differences mean little.
- This is **not** a claim against large GPU models such as LoopMap, GluMap or VidMap
  ([why](docs/design.md)).
- The viewer, surface, shape prior and orthophoto were checked by eye and with synthetic tests
  on one flight, not benchmarked against the laser.

All tables, tests that did not help (learned features, ORB, depth prior, subpixel) and caveats:
[docs/results.md](docs/results.md).

## Limitations

- Needs overlapping photos of a textured, static scene. Water, fog and uniform roofs leave holes.
- Heights follow the GPS: a half metre GPS height error moves the model half a metre. Use RTK
  (Real Time Kinematic) GPS or ground control points for survey work.
- No rolling shutter model (COLMAP has none), and drone video has rolling shutter: expect residual
  error on fast flights. Fly slowly, or use stills with a mechanical or global shutter. One camera
  per run.
- A single straight-down flight can have its focal length, and so its heights, off by about
  2 percent without a warning, so any height from one needs that caveat. The run now says so in
  its warnings. Calibrate the lens once (below) and pass it with `--camera` for survey use.
- The default lens model, `RADIAL`, has no tangential terms and one focal length. For wide angle or
  action camera footage try `--camera-model OPENCV` and compare the reprojection errors in the
  report before trusting `RADIAL`.
- Dense stereo runs on the CPU. Bright, textureless roofs come out with holes.
- The surface is a height map (no walls or overhangs), the shape prior is a heuristic, and the
  orthophoto's occlusion test works on the height grid (overhangs count as solid).
- Tested on 80 image subsets of three-plus flights from one drone and camera. Nothing has been
  tried on thousands of images, and the viewer only in headless Chrome.

## Calibrating a lens once

Print a checkerboard on a flat, rigid surface and count its inner corners (a board of 10 by 7
squares has 9 by 6 inner corners). Photograph it, or film it, at the resolution you will fly at,
from 15 or more angles with the corners reaching the frame edges. Then:

```
ziggurat-sfm-calibrate board_photos/ --board 9x6 --model OPENCV --out mavic.json
ziggurat-sfm flight.mp4 --camera mavic.json
```

It uses Zhang's method (OpenCV `calibrateCamera`), prints the reprojection error and field of
view, and writes the same JSON as `sfm/camera.json`. Add `--compare runs/x/sfm/camera.json` to see
how far a self-calibrated focal length is from the measured one. The calibration is only valid at
the resolution it was shot at. `--camera` needs the incremental mapper.

## Documentation

| Page | Contents |
|---|---|
| [docs/usage.md](docs/usage.md) | `ziggurat-sfm-run`, the full `ziggurat-sfm` option table, outputs, how it works |
| [docs/viewer.md](docs/viewer.md) | Viewer features, `ziggurat-sfm-view` options, orthophoto and shape prior |
| [docs/results.md](docs/results.md) | Every benchmark, check and negative result |
| [docs/benchmarks.md](docs/benchmarks.md) | Reproducing the benchmark; what each script in `benchmarks/` does |
| [docs/design.md](docs/design.md) | What was borrowed and why |
| [docs/report.md](docs/report.md) | Project report: what was built, caveats, next steps |

## Development

```bash
pip install -e ".[test]"       # extras: [learned] ALIKED + LightGlue, [depth] Depth Anything V2, [bench]
pytest -m "not slow"           # a few minutes
pytest                         # includes end to end reconstructions, 15 to 25 minutes on 2 cores
```

The tests render small scenes with exact camera and surface ground truth, so accuracy is
asserted, not eyeballed. Layout: `Ziggurat SFM/` the package (`viewer/` the 3D viewer, its three.js
source in `viewer/src`, rebuilt with `viewer/build.sh`, built files committed), `benchmarks/`
evaluation scripts, `examples/` a no-drone demo, `tests/`, `docs/`.

## Licenses

COLMAP (BSD), LightGlue (Apache 2.0), ALIKED (BSD 3 Clause), Depth Anything V2 Small (Apache
2.0; larger variants are non commercial), three.js (MIT). SuperPoint weights are non commercial.
UAVScenes benchmark data is CC BY-NC-SA 4.0: evaluation only, and it is not in this repository.
The one exception is the reduced AMtown01 demo reconstruction in `docs/demo/`, which is derived from
that data and stays under CC BY-NC-SA 4.0 with attribution to UAVScenes. The code is MIT licensed
(see `LICENSE`).
