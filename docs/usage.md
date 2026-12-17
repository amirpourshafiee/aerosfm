# Usage

## One command from a folder of photos

Setup once (Python 3.10 or newer, and a C compiler: on a Mac run `xcode-select --install`, and
`brew install gcc` for the faster multi thread build):

```
git clone https://github.com/amirpourshafiee/ziggurat-sfm && cd ziggurat-sfm
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

```
ziggurat-sfm-run photos/                    # poses, dense surface, orthophoto, then opens the viewer
ziggurat-sfm-run photos/ --quick            # sparse model only (faster SIFT), a few minutes
ziggurat-sfm-run photos/ --out result/ --hfov 84     # extra options go to `ziggurat-sfm`
python -m ziggurat_sfm.run photos/          # the same, without installing the command
```

Results go next to the folder as `photos_ziggurat_sfm/` (poses in `sfm/`, dense cloud in `map/`,
the page in `viewer.html`). It also takes a video file. Photos with GPS in their EXIF data get
real scale and north; without it the model has an arbitrary scale and orientation. The full run
is CPU heavy: expect tens of minutes for an 80 photo flight on 2 cores.

## The full command line

```bash
# Video with the DJI telemetry file that sits next to it
Ziggurat SFM flight.mp4 --srt flight.srt --hfov 78 --out result/ --dense

# Folder of photos with GPS in their metadata
Ziggurat SFM photos/ --out result/ --dense
```

| Option | Meaning |
|---|---|
| `--hfov` | Horizontal field of view in degrees. **Give it if you know it.** |
| `--camera` | Hold a calibration from an earlier run (`sfm/camera.json`) |
| `--gps-sigma H V` | GPS accuracy in meters. For RTK (Real Time Kinematic): `0.03 0.05` |
| `--dense` | Dense cloud, DSM and orthophoto in `result/map/` |
| `--single-pass` | Skip the cross view check: faster dense stereo, less accurate |
| `--undistort` | Pinhole images and poses, the input for 3D Gaussian Splatting |
| `--learned` | Add ALIKED + LightGlue matches (did not help on the test data) |
| `--mapper global` | GLOMAP instead of incremental mapping |
| `--subpixel` | Align keypoint patches (did not help on the test data) |
| `--depth-prior` | Seed dense stereo with Depth Anything V2 (no measured gain, retested on the corrected laser test) |
| `--calib-store JSON` | Remember well fixed calibrations; solve weak focal flights again with the stored one |
| `--camera-id NAME` | Camera name for `--calib-store` when photos have no EXIF make and model |
| (benchmark) `--gps-seed N` | Draw of the simulated consumer GPS error in `run_benchmark.py` |
| `--dense-iterations N` | Full size PatchMatch iterations (default 4, or 2 with `--coarse-levels`; plain 2 halves dense time, up to 2.4 points less coverage) |
| `--ba-ratio R` | Mapping reruns full bundle adjustment each time the model grows by R (default 1.5, COLMAP 1.1): mapping stage 27 percent faster on AMvalley01, scores unchanged on nine flights |
| `--no-viewer` | Do not write `viewer.html`, the interactive 3D viewer |
| `--fast-sift` | Skip SIFT's doubled first image: 1.2 to 2.4 times faster overall, reference AUC@5 +0.8 to -0.7 on three flights; laser check unchanged |
| `--coarse-levels N` | Match on images shrunk by 2, 4, 8 first (default 0 = off; 1 is 6 to 16 percent faster; ignored with `--depth-prior`) |
| `--prior-tiles N` | With `--depth-prior`, fit the prior's scale per tile on an N by N grid |
| `--prior-normals` | With `--depth-prior`, also seed surface normals from the prior |

Outputs: `result/sfm/sparse/` (COLMAP model), `result/sfm/camera.json` (solved
camera), `result/sfm/report.json` (timings, warnings, whether the optical centre
was solved, how firmly the focal length is fixed), `result/map/`.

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
7. **Dense.** PatchMatch multi view stereo in C. A second pass makes each depth
   agree with its neighbours' depth maps, a median filter removes spikes, and
   fusion keeps only the points where views agree.
