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
- **The drone's laser scanner agrees that stock COLMAP is wrong**: its ground is
  9 to 26 percent too far away. aerosfm is within 1.7 percent on the worst scene
  and within 0.4 percent on the other two.
- **The weak point is focal length over flat ground.** On six more flights
  ([below](#six-more-flights)), all three over the flat town come out 1.7 to 1.9
  percent too deep; the six over hills or valleys are within 0.8 percent. The
  pipeline warns on all three town flights, and reusing a camera calibration
  from a hilly flight fixes them ([below](#reuse-a-camera-calibration)).
- **Do not read too much into small score differences.** The reference poses
  share some of the same weaknesses ([below](#check-against-the-laser-scanner)).
- **Folder in, 3D out.** `aerosfm-run photos/` goes from a folder of photos to a single
  page viewer with a surface mesh, an orthophoto texture and a north up map view
  ([below](#one-command-from-a-folder-of-photos)). The viewer and orthophoto work was checked
  by eye and with synthetic tests on one flight (AMtown01), not benchmarked.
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
- The checks further down were done afterwards on all three scenes, so none of
  them is an untouched test scene any more.

### Six more flights

Later, six more flights from the same drone (AMtown02/03, HKisland02/03,
AMvalley02/03) were run once with the pipeline as it stood, same 80 photo
selection rule. COLMAP baselines were run on them afterwards (table below).

| Flight | Height range | Focal uncertainty | Depth vs laser | Warns | AUC@5 | ATE |
|---|---|---|---|---|---|---|
| AMtown01 | 7 m | 0.158% | 1.017 | yes | 93.3 | 0.33 m |
| AMtown02 | 4 m | 0.094% | 1.018 | yes | 93.4 | 0.36 m |
| AMtown03 | 5 m | 0.077% | 1.019 | yes | 92.1 | 0.41 m |
| HKisland01 | 4 m | 0.027% | 1.003 | no | 91.2 | 0.22 m |
| HKisland02 | 5 m | 0.012% | 1.008 | no | 90.5 | 0.36 m |
| HKisland03 | 5 m | 0.008% | 1.006 | no | 83.5 | 0.33 m |
| AMvalley01 | 112 m | 0.010% | 1.000 | no | 88.1 | 0.18 m |
| AMvalley02 | 99 m | 0.006% | 1.001 | no | 84.3 | 0.16 m |
| AMvalley03 | 100 m | 0.006% | 1.004 | no | 94.9 | 0.17 m |

COLMAP baselines on the same six flights (same 80 photos and degraded GPS as
above, one run each):

| Flight | Method | AUC@1 | AUC@3 | AUC@5 | Rotation | ATE | Focal | Seconds |
|---|---|---|---|---|---|---|---|---|
| AMtown02 | aerosfm | 67.2 | 89.1 | 93.4 | 0.29° | 0.36 m | 1463 | 413 |
| | COLMAP tuned | 68.5 | 89.5 | 93.7 | 0.29° | 0.38 m | 1465 | 822 |
| | COLMAP stock | 0.8 | 16.2 | 36.8 | 3.26° | 2.19 m | 1563 | 798 |
| AMtown03 | aerosfm | 60.4 | 86.8 | 92.1 | 0.35° | 0.41 m | 1466 | 388 |
| | COLMAP tuned | 60.0 | 86.7 | 92.0 | 0.36° | 0.49 m | 1468 | 808 |
| | COLMAP stock | 0.5 | 21.2 | 45.7 | 2.66° | 1.80 m | 1531 | 789 |
| HKisland02 | aerosfm | 54.9 | 84.2 | 90.5 | 0.41° | 0.36 m | 1443 | 447 |
| | COLMAP tuned | 57.7 | 85.2 | 91.1 | 0.38° | 0.36 m | 1444 | 784 |
| | COLMAP stock | 4.1 | 45.3 | 65.5 | 1.34° | 1.92 m | 1621 | 853 |
| HKisland03 | aerosfm | 36.6 | 73.0 | 83.5 | 0.58° | 0.33 m | 1443 | 631 |
| | COLMAP tuned | 36.6 | 73.0 | 83.5 | 0.58° | 0.33 m | 1443 | 796 |
| | COLMAP stock | 5.0 | 42.1 | 63.2 | 1.39° | 2.06 m | 1543 | 887 |
| AMvalley02 | aerosfm | 48.5 | 76.9 | 84.3 | 0.42° | 0.16 m | 1439 | 706 |
| | COLMAP tuned | 48.4 | 76.8 | 84.3 | 0.42° | 0.16 m | 1438 | 1137 |
| | COLMAP stock | 2.8 | 29.9 | 51.7 | 1.43° | 3.81 m | 1520 | 1153 |
| AMvalley03 | aerosfm | 74.4 | 91.4 | 94.9 | 0.24° | 0.17 m | 1440 | 665 |
| | COLMAP tuned | 74.3 | 91.4 | 94.9 | 0.24° | 0.17 m | 1439 | 1107 |
| | COLMAP stock | 5.7 | 43.0 | 63.6 | 0.98° | 3.27 m | 1511 | 959 |

- **Tuned COLMAP matches aerosfm on accuracy, and is slightly ahead on
  HKisland02.** AUC@5 differs by 0.6 points or less on every flight. The
  noise measurement below shows the GPS draw moves aerosfm's AUC@5 by at most
  0.03 on island and valley flights, so HKisland02's gap (AUC@5 91.1 against
  90.5, AUC@1 57.7 against 54.9) is most likely a real, small COLMAP lead. On
  the town flights, where aerosfm's AUC@5 moves 0.33 between draws, the gaps
  are within noise. aerosfm does not beat a correctly configured COLMAP on
  camera pose.
- **aerosfm is faster, not more accurate:** 1.3 to 2.1 times quicker on these
  runs. Timings are single runs on a shared 2 core machine, so treat them as
  rough.
- **Stock COLMAP fails on all six**, as on the first three: focal length 1511 to
  1621 pixels against 1438 to 1468, and AUC@5 of 37 to 66.
- **The town focal bias is not specific to aerosfm.** Tuned COLMAP solves the
  same focal length on the town flights (1465 and 1468), so it carries the same
  roughly 1.8 percent depth error. This is inferred from the focal length;
  dense depth was not run on the COLMAP models.

- **The focal error belongs to the town, not to one flight.** All three town
  flights solve to 1463 to 1466 pixels and come out about 1.8 percent too deep;
  every other flight solves to 1436 to 1443. Height range is not what separates
  them: the island flights barely change height either. The likely difference is
  that the town is flat and the island is hilly, which gives depth variation
  inside every photo.
- **The warning threshold was lowered from 0.1 to 0.05 percent after these
  flights**: at 0.1 the pipeline missed two of the three town flights. 0.05 sits
  between the worst good flight (0.027) and the best bad one (0.077), but it was
  chosen after seeing them, so it is fitted, not tested.
- Dense stereo, 10 views each, the same laser pixels before and after
  (single pass, then the cross view check and median filter):

| Flight | Median error | Within 1% | Error beside depth jumps |
|---|---|---|---|
| AMtown01 (tuning) | 0.31 to 0.25 m | 74% to 76% | 0.59 to 0.50 m |
| AMtown02 | 0.40 to 0.36 m | 69% to 72% | 0.65 to 0.57 m |
| AMtown03 | 0.39 to 0.34 m | 70% to 73% | 0.71 to 0.63 m |
| HKisland01 | 0.32 to 0.28 m | 84% to 87% | 0.43 to 0.36 m |
| HKisland02 | 0.36 to 0.33 m | 80% to 82% | 0.56 to 0.50 m |
| HKisland03 | 0.40 to 0.37 m | 77% to 79% | 0.60 to 0.55 m |
| AMvalley01 | 0.39 to 0.36 m | 83% to 84% | 0.59 to 0.53 m |
| AMvalley02 | 0.38 to 0.35 m | 90% to 91% | 0.59 to 0.55 m |
| AMvalley03 | 0.36 to 0.32 m | 92% to 94% | 0.56 to 0.51 m |

  Every flight improves, by 7 to 12 percent on the eight that played no part in
  tuning. The share of laser pixels with a depth drops by up to 4 points on
  single maps (fusion recovers it, see below).

### Check against the laser scanner

The reference poses come from software, so they can be wrong too. The drone also
carried a LiDAR (Light Detection And Ranging) scanner, which gives a second,
separate opinion. `benchmarks/lidar_pose_check.py` measures two things:

- **Same / turned**: move one image's laser scan into another image using only
  the camera poses being tested, then take the median distance to that image's
  own scan. "Turned" pairs are images taken flying the other way. Lower is better.
- **Depth**: depth of the reconstructed points divided by laser depth at the same
  pixel. 1.000 is perfect.

| Scene | Solution | Same | Turned | Depth |
|---|---|---|---|---|
| AMtown01 | reference | 0.172 m | 0.311 m | |
| | aerosfm | 0.174 m | 0.301 m | 1.017 |
| | COLMAP tuned | 0.174 m | 0.298 m | 1.023 |
| | COLMAP stock | 0.323 m | 0.646 m | 1.183 |
| HKisland01 | reference | 0.178 m | 0.271 m | |
| | aerosfm | 0.204 m | 0.389 m | 1.003 |
| | COLMAP tuned | 0.205 m | 0.383 m | 1.003 |
| | COLMAP stock | 0.426 m | 0.955 m | 1.260 |
| AMvalley01 | reference | 0.318 m | 0.314 m | |
| | aerosfm | 0.376 m | 0.408 m | 1.000 |
| | COLMAP tuned | 0.374 m | 0.406 m | 1.000 |
| | COLMAP stock | 0.892 m | 2.128 m | 1.086 |

Limits of this check: tilting the reference by 0.3 degrees on purpose changes the
"turned" number only a little, so smaller differences are invisible to it. It
cannot see some errors at all (sliding sideways over flat ground), and it relies
on the published scanner to camera calibration.

### Camera model and GPS sensitivity

AUC@5 when the lens model gets two extra (tangential) terms, and with accurate
(RTK, Real Time Kinematic) GPS. Reproduce with
`benchmarks/camera_sensitivity.py`.

| Scene | Default | + tangential | Default, RTK | + tangential, RTK |
|---|---|---|---|---|
| AMtown01 | 93.3 | **38.3** | 92.2 | 94.2 |
| HKisland01 | 91.2 | 79.6 | 91.7 | 82.5 |
| AMvalley01 | 88.1 | 88.5 | 88.2 | 88.9 |

- On AMtown01 the extra terms really break the model: the laser check gets
  clearly worse (0.28 m same, 0.47 m turned).
- On HKisland01 the score drops by 12 points, yet the laser check rates that
  solution **as good as the reference** (0.184 m and 0.262 m), and better than
  the default (0.204 m and 0.389 m). There the reference score is not a reliable
  way to rank the two.
- The RTK columns use the same accurate GPS that positions are scored against, so
  they are partly circular.

So keep the default lens model unless you have a reason and a way to check it.

### Multiview subpixel refinement

Can a point's pixel position be computed more exactly by using all the views that
see it? `aerosfm/multiview.py` aligns each observation to the best view of that
point with patch warping, and searches for the point in further views where the
geometry says it should appear. Result, from the same starting model
(`benchmarks/multiview_ablation.py`):

| Scene | Change | Pixel error | Track length | AUC@5 |
|---|---|---|---|---|
| AMtown01 | none | 0.752 | 4.07 | 93.2 |
| | align + extend, camera held | 0.701 | 5.02 | 93.2 |
| HKisland01 | none | 0.708 | 5.45 | 91.1 |
| | align + extend, camera held | 0.680 | 6.35 | 91.2 |
| AMvalley01 | none | 0.740 | 8.01 | 88.1 |
| | align + extend, camera held | 0.697 | 9.27 | 88.2 |

**It lowers the pixel error and does nothing for the camera poses**, so it is
not part of the pipeline. With the camera left free, the extra points moved
the focal length on AMtown01 the wrong way (AUC@5 93.2 to 88.7, depth 1.017 to
1.027). Matching each view to an averaged patch instead of one view added nothing.

### Dense reconstruction against LiDAR

AMtown01, all 80 views at 640 pixels, median range 77 m. "Reused" holds the
camera calibrated on HKisland01, a different flight.

| Measure | Self calibrated | Reused calibration |
|---|---|---|
| Points | 4.5 million | 4.5 million |
| LiDAR pixels that got a checked depth | 79% | 79% |
| Overall depth scale offset | +1.5% (about 1.2 m) | +0.02% |
| Median depth error | 1.19 m | **0.24 m** |
| Median depth error after removing the scale offset | 0.25 m | 0.24 m |
| Within 1% / 3% of LiDAR, offset removed | 78% / 91% | 78% / 91% |

The run behind the second column took about 20 minutes on an idle 2 core
machine, evaluation included.

**Earlier versions of this table were wrong.** They reported 0.33 m and 0.31 m
because the test put laser points on the wrong pixels; see
[the next section](#lining-up-the-laser). With the repaired test, the earlier
dense stereo scores 0.28 m on the self calibrated model and the current one
0.25 m.

### What the cross view check and median filter add

Self calibrated AMtown01, all 80 views, after fusion:

| Dense stereo | Checked pixels | Median error | Within 1% |
|---|---|---|---|
| Earlier: one pass | 73% | 0.28 m | 79% |
| + median filter | 79% | 0.27 m | 78% |
| + cross view check (default) | 79% | 0.25 m | 78% |

The share within 1% drops slightly because harder pixels now survive fusion. On
exactly the same laser pixels, the median error falls from 0.27 m to 0.23 m and
the share within 1% rises from 80% to 81%.

The settings were picked on 10 AMtown01 views. They were then run once on two
other flights (10 views each, single depth maps before fusion):

| Flight | Median error | Within 1% | Error beside depth jumps |
|---|---|---|---|
| HKisland01 | 0.33 to 0.28 m | 83% to 87% | 0.43 to 0.36 m |
| AMvalley01 | 0.39 to 0.36 m | 83% to 84% | 0.59 to 0.53 m |

The second pass costs about 40 percent more time. `--single-pass` skips it.

Tried and left out: stronger edge weights inside the matching window (no gain),
a color guided median (same result as a plain one), and 8 source views instead
of 4 (about 7 percent lower median error on the same pixels, but 7 points
fewer pixels and twice the second pass time).

### Lining up the laser

A laser test is only as good as the pixel each laser point is compared with.
Two things were wrong:

1. The scans were projected with the camera matrix of the dataset's 3D map. The
   scanner calibration belongs to a different, lab measured matrix.
2. With the right matrix, the scans still sat several pixels from the photo
   edges. `benchmarks/align_laser.py` fits one sideways shift per flight, mostly
   along the flight path, from image edges and laser depth jumps alone.

Depth maps, which the fit never sees, agree with the result on all nine flights
(10 views each, median depth error of the single pass stereo, offset removed):

| Flight | Shift | Map's matrix | Lab matrix | Lab matrix + shift |
|---|---|---|---|---|
| AMtown01 | 0.55 m | 0.38 m | 0.34 m | 0.32 m |
| AMtown02 | 1.00 m | 0.54 m | 0.51 m | 0.42 m |
| AMtown03 | 1.21 m | 0.54 m | 0.51 m | 0.40 m |
| HKisland01 | 0.46 m | 0.37 m | 0.36 m | 0.33 m |
| HKisland02 | 0.93 m | 0.41 m | 0.43 m | 0.37 m |
| HKisland03 | 1.42 m | 0.45 m | 0.47 m | 0.41 m |
| AMvalley01 | 1.26 m | 0.45 m | 0.49 m | 0.39 m |
| AMvalley02 | 2.16 m | 0.51 m | 0.58 m | 0.38 m |
| AMvalley03 | 2.01 m | 0.46 m | 0.53 m | 0.36 m |

The shift differs from flight to flight, 0.46 to 2.16 m, but it follows the
drone's speed (`benchmarks/laser_motion.py`). Rotating each flight's RTK
velocity into the camera frame shows every fitted shift pointing against the
direction of flight (152 to 174 degrees), and each place flies at 3 to 4, 6 to
8 and 9 to 12 m/s with shifts that grow in that order. One time offset for all
nine flights (0.111 s, laser behind the photo) plus one fixed sideways offset
per place fits all eighteen shift numbers to 0.18 m rms, about the scatter of
the fits themselves. The valley's fixed offset is large (0.9 m along track)
and unexplained.

A per photo correction (each scan shifted by its own velocity times the time
offset) was tested and **not kept**. On the town and island flights the speed
varies by under 0.1 m/s within a flight, so it cannot differ from one constant
shift; on the valley flights, the only ones with slow or turning photos, scored
on held out photos against image edges it wins once, loses once and ties once
(0.8651 vs 0.8613, 0.8597 vs 0.8616, 0.8451 vs 0.8457), with its time offset
wandering from 0 to 0.24 s. So the speed link explains why the per flight
shifts differ, but the per flight fit stays.

Before this link was found, the fitting rules had been loosened twice after
looking at results: the search limit from 1.5 to 2 m
(for AMvalley01) and then to 4 m, and the agreement needed between the two
halves of the photos from 0.2 to 0.5 m (three new flights were rejected under
the old rules, yet their depth maps improved by 0.10 to 0.20 m with the shift).
The speed model, which uses no image content, matches every one of the nine
fitted shifts to within 0.35 m, which is independent support for those fits.
Absolute laser numbers in this README carry that uncertainty. Comparisons
between two depth methods on the same laser pixels do not depend on it much.

A first attempt corrected the offset with a small rotation instead. It looked
good on image edges but tilted the laser depths, and the depth maps rejected it.
The pose check below uses the scans as published; applying the shift changes its
depth ratios by less than 0.001.

### Reuse a camera calibration

A near straight down flight cannot pin down focal length well. Every run writes
`sfm/camera.json`; pass it to the next flight with `--camera` to hold it fixed.
Full pipeline runs, self calibrated first, reused second:

| Flight (camera from) | Depth vs laser | AUC@5 vs reference | ATE vs reference |
|---|---|---|---|
| AMtown01 (HKisland01) | 1.017 → **1.001** | 93.3 → 85.6 | 0.33 → 0.39 m |
| HKisland01 (AMvalley01) | 1.003 → 1.003 | 91.2 → 91.5 | 0.22 → 0.24 m |
| AMvalley01 (HKisland01) | 1.000 → 1.001 | 88.1 → 87.8 | 0.18 → 0.25 m |
| AMtown02 (HKisland01) | 1.018 → **1.002** | 93.4 → 87.7 | 0.36 → 0.41 m |
| AMtown03 (HKisland01) | 1.019 → **1.000** | 92.1 → 87.6 | 0.41 → 0.44 m |

On the town flights the depth gets much better while the score against the reference gets
worse. The reference lists a focal length near 1470 pixels for every scene, so it
rewards the long focal length. The laser is the better judge of scale.

Rules for using it:

- Same camera, same lens setting, same image size. The size is checked.
- Calibrate on a flight that does **not** get the weak focal length warning,
  ideally over hilly ground. Do not trust agreement between flights over the
  same place: all three town flights agree on the same wrong focal length.

**Automatic reuse (`--calib-store store.json`).** Instead of passing a camera
file by hand, keep a store. A flight whose focal uncertainty is at or below the
warning threshold adds its calibration (a better one replaces a worse one). A
flight that gets the weak focal warning is solved a second time with the stored
calibration held fixed, in `sfm/calibrated`, and that model is the one used
for dense output; the self calibrated focal length and warnings stay in its
`report.json` under `self_calibrated`. The store is keyed by EXIF make, model,
body serial number and image size. Photos without EXIF (video frames, the
UAVScenes photos) need `--camera-id NAME`, one name per physical camera, so that
two cameras with the same image size never share a lens.

Checked on real flights with the benchmark's degraded GPS: HKisland01 filled
the store (focal 1437 px, uncertainty 0.028 percent); AMtown02 and AMtown03 then
warned, were solved again automatically, and came out at depth ratio 1.002 and
1.000 against the laser, the same as the manual reuse above (1.018 and 1.019
self calibrated). AUC@5 against the reference poses drops to 87.9 and 87.8 for
the reason given above.

### Weak focal length warning

After the sparse model is finished, the pipeline works out how firmly the flight
fixes the focal length (`aerosfm/focal_check.py`): the standard deviation it
would have from random pixel and GPS noise alone, computed on the real cameras
and point tracks. Above 0.05 percent it warns. The number is in `report.json` as
`focal_uncertainty_pct`. Results on nine flights are in
[Six more flights](#six-more-flights): it flags the three that are 1.7 to 1.9
percent off and none of the six within 0.8 percent, with a threshold fitted to
those same flights.

The real error can be many times the number, because small errors the model does
not describe (lens, timing) move a weakly fixed focal length freely. On AMtown01
the photos alone prefer a focal length 1.7 percent too long: with the true camera
positions loosely weighted (2 m), adjustment goes to 1466 pixels and a depth
ratio of 1.017 while the cameras move only 0.4 m. Held tightly (3 cm), the same
positions give 1442 pixels and 1.000.

What helps a weak flight, from the same calculation: a reused calibration, RTK
GPS held tightly, or tilted views. A second flying height helps only with RTK
GPS: with consumer GPS, focal length and all depths can grow together while the
cameras shift in height by a fraction of a metre, which the GPS cannot see.

**Why AMtown01 goes wrong: the optical centre.** On this flight focal length
follows the optical centre (0.39 percent per pixel in x, from the covariance), and
the photos fix the centre only to about 0.3 px. Its solved centre sits about 4 px
from where the two stronger flights put theirs, far outside that noise, and the
focal length goes with it. Holding the centre at another flight's value and
solving everything else again, with consumer GPS:

| Centre held at | Focal | Depth vs laser | Reprojection |
|---|---|---|---|
| Free (pipeline) | 1464 | 1.017 | 0.752 px |
| Value solved on HKisland01 | 1446 | 1.003 | 0.752 px |
| Value solved on AMvalley01 | 1434 | 0.995 | 0.752 px |
| Middle of the image | 1665 | 1.176 | 0.770 px |

The photos cannot tell the first three apart. The covariance predicts the focal
changes to within about 20 percent. Holding the lab measured centre helped
AMtown01 but badly hurt HKisland01 (depth 1.035), so it is not the true centre for
these images. What pushes the centre is not known yet; it is not the lens pattern
below. `report.json` records the coupling as `focal_pct_per_centre_px`.

**A lens effect the camera model misses.** About a third of the reprojection
error is a fixed radial pattern: the mean error oscillates by about 0.65 px with
distance from the centre, the same on AMtown01 and HKisland01. Tangential terms,
a higher radial term and a rolling shutter readout explain under 1 percent of it.
Correcting it from the measured profile lowers the reprojection error from 0.75 to
0.58 px but leaves the focal length where it was (depth 1.022 to 1.026). Whether
it helps poses has not been tested. Inspect a model with
`python benchmarks/camera_residuals.py runs/AMtown01/aerosfm/sparse`.

**Not the lens distortion centre.** COLMAP's lens models put the centre of
distortion at the optical centre. A separate adjustment that lets them differ
(`benchmarks/distortion_centre.py`; with the two locked together it reproduces
COLMAP's result exactly) does not explain the error:

| Flight, GPS | Distortion centre from optical centre | Depth, locked then free |
|---|---|---|
| AMtown01, consumer | (+2.5, -12) px | 1.017 then 1.010 |
| AMtown01, RTK | (-3, -13) px | 1.000 then 1.005 |
| HKisland01, consumer | (+6.5, -43) px | 1.003 then 1.004 |

A property of the lens should be the same on every flight; this lands 30 px
apart, improves the fit to the photos by 1 percent at most, and makes the good
results slightly worse. On synthetic data the same code recovers a planted
offset to within 0.5 px, so a real, consistent offset would have shown.

**Attitude priors would not help.** A prior on camera tilt from the drone's IMU
(Inertial Measurement Unit) and gimbal of 0.5 to 1 degree, typical for a
consumer drone, leaves the AMtown01 number unchanged; even 0.05 degrees only
lowers it from 0.20 to 0.13 percent. So they were not built.

### Flight headings and the town focal error

A 2025 study of constant pitch drone surveys ([Ho et al., Remote Sensing
17(12):2030](https://doi.org/10.3390/rs17122030)) found that focal length and
the vertical optical centre become indeterminate from photos alone when every
strip is flown the same way, and fixed it with cross strips. That fits the town
flights: their 80 photos face only two opposite headings (one flight axis),
while the island and valley flights cover five to seven of eight 45 degree
heading bins.

Test, done in reverse because the town data holds no cross strip photos: on
three flights that do have mixed headings, keep only the photos within 22.5
degrees of the main flight axis, and compare with a random subset of the same
size (one run each, consumer GPS as before).

| Flight | Photos | Focal, two headings | Focal, mixed | Depth vs laser, two headings | Depth vs laser, mixed |
|---|---|---|---|---|---|
| HKisland01 | 43 | 1454 | 1447 | 1.002 | 1.007 |
| HKisland02 | 42 | 1457 | 1445 | 1.007 | 1.000 |
| AMvalley01 | 59 | 1440 | 1434 | 0.996 | 1.001 |

Dropping the cross headings raises the focal length every time (6 to 12 px,
toward the town's 1463 to 1466), but the depth error does not follow: two of
three two heading subsets are no worse against the laser, and none comes near
the town's 1.8 percent. So heading variety alone does not explain the town
error on this evidence, and fetching cross strip town photos (which would need
new downloads, if the flights have any) was not done. Flat ground remains the
more likely cause. Caveats: three flights, one random subset each, and the two
heading subsets also differ in spatial layout.

### Depth prior, retested

The Depth Anything V2 prior was first judged "no gain" before the laser test
was repaired. It was rerun on the corrected test (10 views per flight, same
laser pixels, median error in metres), with two additions taken from recent
PatchMatch work that starts from monocular depth (DVP-MVS, SED-MVS): fitting
the network's scale per tile of a 4 by 4 grid instead of once per image
(`--prior-tiles 4`), and seeding surface normals from the prior
(`--prior-normals`).

| Flight | No prior | Plain prior | Tiled fit | Tiled fit and normals | Prior alone, plain / tiled |
|---|---|---|---|---|---|
| AMtown02 | 0.351 | 0.351 | 0.352 | 0.353 | 1.91 / 1.26 |
| HKisland02 | 0.328 | 0.327 | 0.326 | 0.328 | 3.31 / 1.45 |
| AMvalley02 | 0.353 | 0.353 | 0.353 | 0.354 | 3.56 / 1.63 |

- **Still no gain.** Every variant lands within 0.002 m of no prior. Normals
  make the error beside depth jumps slightly worse (0.565 to 0.577 m on
  AMtown02, 0.496 to 0.510 m on HKisland02).
- The tiled fit does make the prior itself much better (1.3 to 1.6 m instead of
  1.9 to 3.6 m), but it is still four times worse than stereo, and PatchMatch
  reaches the same answer from a random start.
- **It does not buy speed either.** At 2 PatchMatch iterations instead of 4,
  with or without the prior, the error is the same as at 4 iterations (0.350 /
  0.331 m without, 0.352 / 0.329 m with) and coverage drops about 1.5 points
  either way. The prior costs about 4 seconds of network time per image on CPU.
The prior stays optional and off by default.

### Two PatchMatch iterations instead of four

Tested on all nine flights (10 views each, no prior, same laser pixels for
error; coverage over all laser pixels). The rule was set before the runs:
switch the default only if median error stays within 0.005 m on every flight,
coverage drops by 2 points or less, and time drops by at least 25 percent.

| Flight | Median error, 4 / 2 | Coverage, 4 / 2 | Error beside depth jumps, 4 / 2 |
|---|---|---|---|
| AMtown01 | 0.246 / 0.248 m | 85.9 / 84.5 % | 0.487 / 0.485 m |
| AMtown02 | 0.349 / 0.350 m | 87.7 / 86.2 % | 0.564 / 0.566 m |
| AMtown03 | 0.333 / 0.335 m | 85.9 / 84.2 % | 0.613 / 0.615 m |
| HKisland01 | 0.279 / 0.284 m | 90.8 / 88.9 % | 0.357 / 0.370 m |
| HKisland02 | 0.327 / 0.331 m | 88.4 / 86.4 % | 0.496 / 0.503 m |
| HKisland03 | 0.368 / 0.369 m | 86.7 / 84.3 % | 0.548 / 0.551 m |
| AMvalley01 | 0.361 / 0.360 m | 98.8 / 98.7 % | 0.534 / 0.528 m |
| AMvalley02 | 0.353 / 0.353 m | 97.6 / 97.5 % | 0.549 / 0.546 m |
| AMvalley03 | 0.318 / 0.317 m | 98.9 / 98.8 % | 0.512 / 0.508 m |

- **Time:** same session runs on AMtown01, HKisland03 and AMvalley01 took 748,
  678 and 678 s at 4 iterations and 357, 334 and 316 s at 2, about **half**.
  Reruns at 4 iterations reproduced the stored depth maps exactly.
- **Accuracy:** within 0.005 m everywhere; the island flights lose the most
  (up to 0.005 m median, 0.013 m beside depth jumps).
- **Coverage:** 1.4 to 2.4 points lower on town and island flights, about 0.1
  on valley flights. HKisland03 (2.4) breaks the rule.
- **Verdict:** the default stays at 4. `--dense-iterations 2` is available
  when time matters more than the last 2 percent of coverage.

### Coarse to fine matching (option)

The idea: match on half size images first (4 iterations, about a quarter of the
pixels), copy that depth and surface direction up to full size, then run only 2
full size iterations (`aerosfm/dense/mvs.py`, `coarse_to_fine`). The second pass
(the cross view check) also runs 2 iterations. I expected it to fill more of
the flat, low texture areas. **It does not**: coverage is not higher than with 4
plain iterations. What it gives is speed at about the same accuracy.

This section was measured with the matcher as it was before
[the faster matcher](#a-faster-matcher). The rule was written down before the
nine flight run (in my working notes, not in the repo): make it the default only if median error stays within 0.005 m on
every flight, coverage drops by at most 2 points on every flight, and time
drops by at least 25 percent. Same 10 views per flight and the same laser pixels
as the two iteration test above; "4" is the stored 4 iteration result.

| Flight | Median error, 4 / coarse | Coverage, 4 / coarse | Error beside depth jumps, 4 / coarse |
|---|---|---|---|
| AMtown01 | 0.247 / 0.250 m | 85.9 / 85.7 % | 0.488 / 0.509 m |
| AMtown02 | 0.351 / 0.355 m | 87.7 / 87.5 % | 0.565 / 0.584 m |
| AMtown03 | 0.334 / 0.337 m | 85.9 / 85.7 % | 0.615 / 0.626 m |
| HKisland01 | 0.279 / 0.279 m | 90.8 / 91.1 % | 0.357 / 0.358 m |
| HKisland02 | 0.328 / 0.329 m | 88.4 / 88.7 % | 0.497 / 0.506 m |
| HKisland03 | 0.369 / 0.372 m | 86.7 / 87.1 % | 0.550 / 0.558 m |
| AMvalley01 | 0.361 / 0.361 m | 98.8 / 98.8 % | 0.534 / 0.539 m |
| AMvalley02 | 0.353 / 0.354 m | 97.6 / 97.6 % | 0.549 / 0.549 m |
| AMvalley03 | 0.318 / 0.316 m | 98.9 / 98.9 % | 0.512 / 0.514 m |

- **Rule:** passed at the time. The largest median change is +0.004 m (AMtown02), the
  largest coverage drop 0.2 points.
- **Time:** 424, 381 and 389 s on AMtown01, HKisland03 and AMvalley01, against
  748, 678 and 678 s at 4 iterations in an earlier session (43 to 44 percent
  less). Machine speed differs between sessions, so I repeated HKisland03 in
  one session: 564 s at 4 iterations, 410 s coarse to fine, **27 percent less**.
  Take 27 to 44 percent. Plain 2 iterations took 357, 334 and 316 s on those
  three, so coarse to fine is 14 to 23 percent slower than that, and keeps
  the coverage that plain 2 iterations lost (HKisland03 87.1 against 84.3 percent).
- **What it costs:** the error beside depth jumps rises by 0.01 to 0.02 m on the
  three town flights (2 to 4 percent), and by under 0.01 m elsewhere. That
  measure was not part of the rule.
- **Not tested:** three coarse levels, a coarse level without the second
  pass, other image sizes, and the depth prior (it is not used together with it).
- **Verdict after the faster matcher:** the speed saving shrank to 6 to 16
  percent (see below), under the 25 percent rule, so **it is off by default**
  (`--coarse-levels 1` turns it on, with 2 full size iterations).

On AMtown01 the other settings tried were one full size iteration (299 s,
coverage 84.7, median 0.255 m: too lossy) and two coarse levels (450 s, same
accuracy as one).

### A faster matcher

The matching code (`aerosfm/dense/patchmatch.c`) spent most of its time in the
cost of one candidate plane in one source image. I split that function into
three plain loops (where the 36 sample points land, the bilinear lookups, the
sums), which the compiler can turn into vector code, and it now stops at once
when most of the patch falls outside the source image. The maths is the same.
A profile of a full dense run (HKisland03, 10 views) shows 56 matcher calls
taking 102 of 106 seconds, so this is where the time was.

- **Speed:** one matcher call on two AMtown01 views took 18.7 s before and 3.6 s
  after (5 times). A full 10 view dense run of HKisland03, plain 4 iterations,
  took 564 s before and 115 s after, in the same session (4.9 times). Against
  the earlier session times it is 5.7 and 5.9 times on AMvalley01 and AMtown01.
- **Same result:** about 96 percent of depth values come out bit for bit
  identical on a test pair, the rest differ by rounding, and fewer than 0.02
  percent differ by more than 1 percent. The rule written first was that median
  error stays within 0.002 m and coverage within 0.5 points of the stored 4
  iteration maps on every flight. On all nine flights the largest median change
  is 0.0004 m and coverage did not change at the first decimal.
- **Coarse to fine is no longer worth it by default.** Plain 4 iterations and
  coarse to fine took 115 / 96 s (HKisland03), 120 / 114 s (AMvalley01) and
  127 / 107 s (AMtown01) in one session: 6 to 16 percent less, under the
  25 percent rule, so the default is back to plain 4 iterations. Plain 2
  iterations is still available.
- **Tried and dropped:** skipping a propagated plane that matches the current
  one (no time saved), and precomputing the per source projection terms per
  pixel (4 to 6 percent faster, more code; not kept).
- **Limits:** timings are from a 2 core machine with no graphics processor.
  Rounding differences mean a rerun on another processor can differ in a few
  pixels, as before.

### Where the dense holes are (why there is no planar prior)

I wanted to add a planar prior for flat, low texture ground (as in ACMP, which
fills such areas with planes through confident neighbours). Before building it
I looked at what the empty pixels of the stored 4 iteration maps are, on the 10
reference views of every flight. Holes are 10 to 45 percent of the pixels (the laser coverage
reported above is on laser pixels only, 86 to 99 percent, so the two differ). A hole counts as "textureless" if the pixel
variance in a 12 by 12 window is below the matcher's own cutoff (2e-5), as
"border" if it is within 40 pixels of the image edge, otherwise "other".

| Flight | Holes | Textureless | Border | Other |
|---|---|---|---|---|
| AMtown01 / 02 / 03 | 18 / 17 / 19 % | 3 / 3 / 4 % | 39 / 41 / 38 % | 58 / 56 / 58 % |
| HKisland01 / 02 / 03 | 36 / 40 / 45 % | 3 / 3 / 2 % | 34 / 32 / 31 % | 63 / 65 / 67 % |
| AMvalley01 / 02 / 03 | 10 / 13 / 11 % | 0 / 0 / 0 % | 75 / 65 / 64 % | 25 / 35 / 35 % |

On the two maps I looked at (AMtown01 and HKisland03), the "other" holes are
tree canopy, sea and its shadow, and a strip where the sources do not overlap
the reference. Flat ground is not what is missing; I did not look into why
matching fails on canopy and water. A planar prior could at most reach
the 0 to 4 percent of holes that are textureless, under half a point of
coverage, and on sea or canopy it would invent surfaces. **Not built.**
This was a one off check; the script is not in the repo.

### Where the sparse time goes, and faster SIFT (option)

Time split of the full aerosfm run on eight flights (AMtown01 is left out:
its features were cached). Mean total 547 s, so the sparse stage takes about
five times as long as dense stereo does now (about 115 s).

| Stage | Share of time | Range over flights |
|---|---|---|
| SIFT feature extraction | 36 % | 28 to 49 % |
| Feature matching | 18 % | 12 to 27 % |
| Geometric verification | 3 % | 2 to 6 % |
| Mapping (incremental) | 30 % | 16 to 42 % |
| Final bundle adjustment | 13 % | 7 to 19 % |

Extraction is slow, I believe, because COLMAP's SIFT starts by doubling the
image (`first_octave = -1`), so a 1600 pixel image is processed at 3200 pixels.
Setting it to 0 cut extraction 3.4 to 3.8 times on the three flights. It
does not depend much on the feature cap (measured on 6 images: 2.1 s per
image at 8192 features, 2.3 s at 2048). `--fast-sift` sets `first_octave = 0`. The
rule written before the runs: make it the default only if on every flight
AUC@5 stays within 0.5 points, AUC@1 within 2, focal within 5 px, and total time
drops by 25 percent. One run each, same session as the default:

| Flight | Setting | AUC@1 | AUC@5 | Seconds | Laser same / turned | Depth vs laser |
|---|---|---|---|---|---|---|
| HKisland01 | default | 56.4 | 91.2 | 572 | 0.204 / 0.390 m | 1.0034 |
| | `--fast-sift` | 60.1 | 92.0 | 240 | 0.205 / 0.379 m | 1.0045 |
| | fast SIFT, 1200 px | 60.1 | 92.0 | 147 | 0.207 / 0.378 m | 1.0033 |
| AMtown02 | default | 67.7 | 93.5 | 417 | 0.256 / 0.424 m | 1.0183 |
| | `--fast-sift` | 64.1 | 92.8 | 247 | 0.260 / 0.417 m | 1.0200 |
| | fast SIFT, 1200 px | 57.6 | 91.5 | 140 | 0.259 / 0.419 m | 1.0183 |
| AMvalley01 | default | 50.0 | 88.2 | 744 | 0.374 / 0.407 m | 1.0001 |
| | `--fast-sift` | 50.1 | 88.2 | 635 | 0.378 / 0.409 m | 1.0002 |
| | fast SIFT, 1200 px | 49.3 | 88.0 | 309 | 0.379 / 0.409 m | 1.0004 |

- **The rule fails, so it is not the default.** On AMtown02 `--fast-sift` loses
  0.7 AUC@5 and 3.6 AUC@1 (town noise from the GPS draw is 0.33 and 1.7), and on
  AMvalley01 it saves only 15 percent because mapping dominates there. The
  1200 pixel variant loses 2.0 AUC@5 and 10 AUC@1 on AMtown02.
- **The laser sees no loss.** Same and turned distances and depth ratios are
  equal within about 0.01 m and 0.002 on all three flights, for every setting.
  So the lower reference scores on AMtown02 are not confirmed by the laser;
  the reference poses may reward the doubled image's finer features, or it may
  be a real small loss the laser check is too coarse to see (it cannot see
  differences under about 0.3 degrees). I cannot tell which from this data.
- **HKisland01 gains** 0.8 AUC@5 and 3.7 AUC@1 with it, more than the island
  noise (0.03). Three flights are too few to say when it helps.
- **Use it** when time matters more than the last point of reference score:
  1.2 times faster on valley flights, 1.7 to 2.4 times on town and island
  flights, with fewer sparse points (HKisland01 44 thousand against 77
  thousand). Not tested with the dense stage, or on the other six flights.

### ORB, AKAZE and KAZE instead of SIFT (tested, no gain)

Same test as above on AMvalley01: same 795 pairs and mapper, binary descriptors matched
with Hamming distance, ratio test 0.8 plus mutual check, up to 8192 keypoints (AKAZE
threshold 0.0002 gives about 7000 to 18000 before the cap). One run each.

| Features | Registered | AUC@1 | AUC@5 | Focal px | Laser same / turned m | Depth ratio | Points |
|---|---|---|---|---|---|---|---|
| SIFT (default) | 80 of 80 | 50.0 | 88.2 | 1436 | 0.376 / 0.408 | 1.0001 | 84k |
| ORB | 80 of 80 | 50.7 | 88.3 | 1444 | 0.399 / 0.422 | 1.0002 | 54k |
| AKAZE | 80 of 80 | 46.2 | 87.4 | 1441 | 0.407 / 0.415 | 1.0027 | 61k |

- **ORB ties SIFT on the reference score, it does not beat it.** Differences of 0.7 AUC@1 and
  0.1 AUC@5 are inside the run-to-run noise measured earlier. The laser check is slightly
  worse for both (0.02 to 0.03 m). AKAZE is a little worse on every measure.
- **Focal length differs by 5 to 8 px from SIFT's**, and I do not know which is closer to
  the truth.
- **Time**: ORB extraction took 6 s against 184 s for SIFT, but my Hamming matcher
  (OpenCV brute force, one thread, mutual check) took 390 s against 82 s for SIFT matching,
  so extraction plus matching was slower in total (396 s against 266 s). A faster matcher
  was not tried. Mapping was shorter for ORB (184 s against 277 s) with fewer points; the
  SIFT row here is an older run at the old BA ratio, so I do not claim that as a gain.
- **KAZE (floating point descriptors, L2 matching, threshold 0.0003, up to 8192 keypoints)**:
  80 of 80 registered, AUC@1 48.8, AUC@5 87.9, focal 1440 px, laser 0.403 / 0.419 m, depth
  ratio 1.0015, 59k points. Between ORB and AKAZE on score, with the same slightly worse
  laser check. It is the slowest: extraction 166 s (SIFT 184 s), matching 708 s
  (SIFT 82 s, unoptimised brute force), total 1236 s.
- **Verdict**: not adopted. ORB is the only one worth a second look, as a speed option, if
  matching were made fast and it held on other flights. Only one flight was tested.

### SuperPoint and ALIKED instead of SIFT (tested, does not help)

Question: would learned features (SuperPoint or ALIKED, matched with LightGlue) beat SIFT?
Test: AMvalley01, same pairs (795), same mapper, learned features only, 2048 keypoints per
image (SIFT uses up to 8192), CPU only. One run each.

| Features | Registered | AUC@1 | AUC@5 | Points | Seconds |
|---|---|---|---|---|---|
| SIFT (default) | 80 of 80 | 50.0 | 88.2 | 83.7k | 463 to 744 |
| SuperPoint + LightGlue | 54 of 80 | 14.2 | 35.9 | 13.0k | 1422 |
| ALIKED + LightGlue | 54 of 80 | 11.3 | 34.7 | 14.5k | 1323 |

- **Result: much worse and about two to three times slower on this CPU.** Both learned
  detectors lost the same 26 images.
- **Confound**: the learned runs were capped at 2048 keypoints. I did not test 8192 for them,
  and I do not know whether that is why 26 images failed to register. A merged run with SIFT
  was tried earlier for ALIKED and also hurt (86.9, see DESIGN.md).
- SuperPoint's weights carry a non-commercial license, so even a win would limit use.
- Options `aliked_only`, `superpoint_only`, `superpoint_plus_sift` exist in the benchmark.

### One command from a folder of photos

Setup once (Python 3.10 or newer, and a C compiler: on a Mac run `xcode-select --install`, and
`brew install gcc` for the faster multi thread build):

```
git clone https://github.com/amirpourshafiee/aerosfm && cd aerosfm
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

```
aerosfm-run photos/                    # poses, dense surface, orthophoto, then opens the viewer
aerosfm-run photos/ --quick            # sparse model only (faster SIFT), a few minutes
aerosfm-run photos/ --out result/ --hfov 84     # extra options go to `aerosfm`
python -m aerosfm.run photos/          # the same, without installing the command
```

Results go next to the folder as `photos_aerosfm/` (poses in `sfm/`, dense cloud in `map/`,
the page in `viewer.html`). It also takes a video file. Photos with GPS in their EXIF data get
real scale and north; without it the model has an arbitrary scale and orientation. The full run
is CPU heavy: expect tens of minutes for an 80 photo flight on 2 cores.

### 3D viewer

Every run writes `viewer.html` next to the results (skip it with `--no-viewer`). It is one
file: double click it, or run `aerosfm-view result/`. It needs no server and no internet.

```
aerosfm-view result/                     # open a folder written by aerosfm
aerosfm-view result/ --images photos/    # embed the photos (needed if the run has no inputs.json)
aerosfm-view model/sparse --dense dense.ply -o scene.html --no-open
aerosfm-view result/ --no-surface        # points only; --surface-cells N sets the mesh detail
```

What you can do in it:

- **Surface**: a smoothed, hole filled mesh with photo colours and shading, built from the
  dense cloud (press U to toggle; colour by photo, height, or neutral grey to judge the shape).
  It is a height map (one height per ground cell), so it has no overhangs or facades, and
  holes bigger than about 6 cells are left open on purpose. Needs a dense cloud.
  **Aerial shape prior** (on by default, `--no-shapes` to turn off): tall (over 2 m), non green
  objects are assumed man made. Their outline is snapped to a rotated rectangle, circle or
  simple polygon, the top is replaced by a fitted plane when it is planar, and anything
  sticking out of the outline is cut back to the ground. Green things stay organic, only
  single cell spikes are removed. Each change is gated (outline overlap at least 0.8, top
  planar within 0.7 m), otherwise the object is left as measured. It is a heuristic: it can
  square off an irregular building or flatten a pitched roof it should not, so compare with
  `--no-shapes` when exactness matters.
- **Orthophoto and map view**: the surface is textured with an orthophoto built from your
  photos (each ground point is looked up in the photos that see it, weighted towards views that
  look straight down, one brightness gain per photo). Press N or the Map button for a north up,
  almost orthographic top view like a web map. Limits: no occlusion test (a little roof colour
  can leak onto ground behind tall buildings), no full colour balancing, and holes in the dense
  cloud stay empty. `--no-ortho` skips it, `--ortho-size PX` sets the texture size (3072 default).
- **Layers**: dense cloud, **sparse SIFT points** (the 3D points triangulated from SIFT
  matches, with an option to colour them by height, reprojection error, or number of
  images that see each one), cameras, flight path, ground grid.
- **Images**: click a camera or pick it from the list to fly to its viewpoint. The photo
  appears with its **SIFT keypoints** drawn on it (green: has a 3D point, amber: none),
  and the 3D points that image sees light up. Click a green keypoint to find its 3D point.
- **Measure**: press M and click two points (distance, horizontal and vertical parts).
- Fit, top and side views, light or dark theme, screenshot, keyboard shortcuts (press ?).

Limits: the surface grid comes from the full dense cloud (up to 400 thousand cells by
default); the point layer is thinned to 800 thousand points by default (`--max-dense`), and
only 2500 unmatched keypoints per image are embedded (`--max-unmatched`), to keep the file
small; a typical 80 photo flight gives 15 to 35 MB. Distances are in the model's units
(metres when the photos have GPS). The viewer was checked in headless Chrome with software
rendering; I have not tried it on Safari, Firefox or a phone. The viewer source is in
`aerosfm/viewer/src`, rebuilt with `aerosfm/viewer/build.sh` (needs node); the built file
is committed so a normal install does not need node.

### Fewer global bundle adjustments in mapping (default)

Mapping is 30 percent of sparse time. COLMAP's incremental mapper reruns a full
bundle adjustment (BA) each time the model grows by 10 percent (ratio 1.1). `--ba-ratio R`
sets that factor; the default is now 1.5 (COLMAP: 1.1).

Rule written before the test: it becomes the default only if on every tested flight
AUC@5 stays within 0.5, AUC@1 within 2, focal length within 5 px, and the mapping stage
is at least 25 percent faster on AMvalley01.

Mapping alone on AMvalley01 (stored database): 327 s at 1.1, 224 s at 1.5, 209 s at 2.0.
Fewer BA iterations gave no gain (374 s).

Full pipeline, reference scores (one run each; first three flights also tested at 2.0):

| Flight | AUC@1 1.1 / 1.5 | AUC@5 1.1 / 1.5 | Mapping seconds 1.1 / 1.5 / 2.0 |
|---|---|---|---|
| AMvalley01 | 50.0 / 50.0 | 88.15 / 88.16 | 307 / 223 / 210 |
| HKisland01 | 56.4 / 56.4 | 91.23 / 91.24 | 190 / 146 / 127 |
| AMtown02 | 67.3 / 66.5 | 93.46 / 93.30 | 74 / 43 / 38 |
| AMtown01 | 66.5 / 67.5 | 93.30 / 93.49 | not timed per stage |
| AMtown03 | 60.4 / 61.5 | 92.09 / 92.30 | not timed per stage |
| HKisland02 | 54.9 / 54.8 | 90.51 / 90.51 | not timed per stage |
| HKisland03 | 36.6 / 36.6 | 83.50 / 83.49 | not timed per stage |
| AMvalley02 | 48.5 / 48.6 | 84.34 / 84.37 | not timed per stage |
| AMvalley03 | 74.4 / 74.4 | 94.87 / 94.87 | not timed per stage |

- **Rule passed**: largest AUC@5 change is -0.16, largest AUC@1 change -0.8 (AMtown02),
  focal within 0.4 px on the three flights where it was compared. Mapping stage 27 percent
  lower on AMvalley01 at 1.5 (32 percent at 2.0).
- **Why 1.5 and not 2.0**: 2.0 saves a little more but I only tested it on three flights
  from one camera type. 1.5 is the smaller departure from COLMAP.
- **Caveats**: one run each; the earlier numbers for 1.1 on six flights come from older runs,
  so small differences (under 0.3 AUC@5, up to about 1 AUC@1) are inside the GPS-draw noise
  measured earlier. Total pipeline seconds from older runs are not comparable (extraction
  was cached in the new runs), so I do not quote an overall speedup. Savings are mapping
  stage only, about 25 to 40 percent of that stage.


### Run to run noise

How much of a difference between two runs is noise? The only random input to
the pose benchmark is the simulated consumer GPS error (every other step is
seeded), so each flight was rerun with three more GPS draws
(`run_benchmark.py --gps-seed N`) for aerosfm and one more for tuned COLMAP. The
table gives the range over the draws (4 for aerosfm, 2 for COLMAP).

| Flight | Method | AUC@1 | AUC@5 | ATE | Focal | Depth vs laser |
|---|---|---|---|---|---|---|
| AMtown01 | aerosfm | 66.5 to 68.1 | 93.3 to 93.6 | 0.325 to 0.343 m | 1463.3 to 1466.6 | 1.013 to 1.016 |
| | COLMAP tuned | 66.7 to 67.0 | 93.3 to 93.4 | 0.368 to 0.370 m | 1470.7 to 1471.1 | |
| HKisland01 | aerosfm | 56.3 | 91.2 | 0.222 m | 1436.9 to 1437.1 | 0.999 to 1.003 |
| | COLMAP tuned | 57.0 | 91.4 | 0.219 to 0.220 m | 1436.4 | |
| AMvalley01 | aerosfm | 49.9 to 50.0 | 88.1 to 88.2 | 0.176 to 0.178 m | 1436.0 to 1436.1 | 0.994 to 1.004 |
| | COLMAP tuned | 49.9 | 88.1 | 0.179 m | 1435.1 | |

- **Pose:** on island and valley flights aerosfm barely moves (AUC@5 within
  0.03, focal within 0.2 px). On the town flight it moves several times more
  (AUC@1 by 1.7, focal by 3.3 px), as expected where the focal length is weakly
  fixed. Tuned COLMAP hardly moves on any flight, which suggests the GPS draw
  has little influence on its solution.
- **Depth against the laser** moves by 0.004 to 0.010 between draws, so depth
  ratio differences under about 0.01 are not meaningful. The town error (1.013
  to 1.016 here) and the fix by calibration reuse (to 1.002 and 1.000) are well
  outside that.
- **Earlier verdicts, rechecked:** the heading test's focal shifts (6 to 12 px
  on island and valley subsets) are far above the 0.2 px noise there, but its
  depth differences (0.005 to 0.007) are inside the depth noise, which is
  consistent with "focal moves, depth does not". The dense comparisons (depth
  prior, iterations, cross view check) reuse one sparse model per flight and
  the dense step is deterministic, so they are paired and not affected by this
  noise. The one verdict that changed is HKisland02 against tuned COLMAP
  (above): a small real lead for COLMAP rather than a tie.
- Limits: three flights, four draws; GPS draws only (the image matching and
  bundle adjustment seeds were not varied).

### Shadow check on heights

A shadow is a second ruler for height that needs no laser and no focal length:
height = shadow length x tan(sun elevation). The sun angle follows from the time
and place of the flight, and the shadow length is horizontal, so it is set by the
GPS positions of the cameras. `aerosfm/shadows.py` finds walls that face away
from the sun in the height map, then reads the roof edge and the shadow tip from
the photos.

AMtown01 (sun 69 degrees high). The scale is true height over reconstructed
height, so 1.000 means heights are right:

| Model | Laser says | Shadows say | Heights stretched by 1.1, expected | measured |
|---|---|---|---|---|
| Self calibrated | 0.985 | 1.025 &plusmn; 0.017 | 0.932 | 0.937 |
| Reused calibration | 1.000 | 1.017 &plusmn; 0.022 | 0.925 | 0.921 |

(&plusmn; is one standard error, from resampling 15 m blocks, about 350 to 380 edges.)

- **It works as a measurement.** A known error put into the heights comes out as
  that error, for 10 and for 25 percent.
- **It is too coarse to fix a 2 percent error here.** It reads 2 to 4 percent high
  compared with the laser, and cannot tell the two models apart. The likely cause
  is that stereo rounds off roof edges, but that has not been shown. It reads
  slightly worse on the current dense maps than on the earlier one pass maps.
- **Use it as a free sanity check** for large height errors, several percent and up.
- A lower sun casts longer shadows and should be more precise. Not tested: the
  scene with a low sun has no flat ground under its shadows.

It is not part of the pipeline. After the dense step:

```bash
python benchmarks/shadow_scale.py data/AMtown01 runs/AMtown01/aerosfm/sparse runs/dense
```

## Install

```bash
pip install -e ".[test]"          # core: pycolmap, numpy, scipy, opencv
pip install -e ".[learned]"       # optional ALIKED + LightGlue matching
pip install -e ".[depth]"         # optional Depth Anything V2 depth prior
pip install -e ".[bench]"         # benchmark download
```

A C compiler is needed; the C parts compile on first use. GCC with OpenMP is best (on a Mac,
`brew install gcc`); without it the build falls back to one thread and the dense stage is
slower. On a Mac, `xcode-select --install` gives a compiler. The Mac fallback was written
without a Mac to test on, so report any build failure.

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

## Reproduce the benchmark

```bash
python benchmarks/fetch_data.py AMtown01 HKisland01 AMvalley01 --out data/
# the six later flights: AMtown02 AMtown03 HKisland02 HKisland03 AMvalley02 AMvalley03
python benchmarks/run_benchmark.py data/AMtown01 --out runs/AMtown01
python benchmarks/align_laser.py data/AMtown01      # once per flight, before eval_dense
python benchmarks/eval_dense.py data/AMtown01 runs/AMtown01/aerosfm/sparse --out runs/dense
# accuracy checks against the laser scanner, after the runs above
python benchmarks/camera_sensitivity.py data/AMtown01 runs/AMtown01
python benchmarks/lidar_pose_check.py data/AMtown01 runs/AMtown01
python benchmarks/multiview_ablation.py data/AMtown01 runs/AMtown01
python benchmarks/shadow_scale.py data/AMtown01 runs/AMtown01/aerosfm/sparse runs/dense
```

## Tests

```bash
pytest -m "not slow"     # seconds
pytest                   # includes end to end reconstructions, 15 to 25 minutes on 2 cores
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
- On a single straight down flight the focal length can be off by about 2 percent,
  and heights with it, without a warning. See `--camera`.
- Dense stereo runs on the CPU. Bright, textureless roofs come out with holes.
- The surface mesh is a height map (no walls, no overhangs), the shape prior is a heuristic,
  and the orthophoto has no occlusion test or full colour balancing. All three were tried on
  one flight.
- Tested on 80 image subsets. Nothing here has been tried on thousands of images.

## Licenses

COLMAP (BSD), LightGlue (Apache 2.0), ALIKED (BSD 3 Clause),
Depth Anything V2 Small (Apache 2.0; larger variants are non commercial).
UAVScenes benchmark data is CC BY-NC-SA 4.0: evaluation only, do not ship it.
