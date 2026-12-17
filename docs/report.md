# Ziggurat SFM project report

Date: 2026-12-15. Status: working research prototype, private repository.

SfM means structure from motion, MVS multi-view stereo, BA bundle adjustment, GPS Global
Positioning System, AUC area under the curve, ATE absolute trajectory error, LiDAR here
means the laser scanner on the drone. Detailed numbers and caveats are in
[README.md](../README.md); design decisions are in [design.md](design.md).

## 1. What this is

A CPU-only pipeline that turns drone photos or video into georeferenced camera poses, a
sparse model, a dense point cloud, a Digital Surface Model and an orthophoto. It is built on
COLMAP (through pycolmap 4.2.1) with a custom dense stage (PatchMatch MVS in C). It was
benchmarked on nine UAVScenes flights (80 photos each, 2 CPU cores, no GPU).

## 2. Headline results (honest version)

- Pose accuracy is **tied with carefully tuned COLMAP**, not better: mean AUC@5 about 90
  for both across nine flights. Stock COLMAP settings score 52.5 on the same flights.
- The wins over tuned COLMAP are defaults (the right camera model and optical centre solved
  by default), a guard against degenerate flights, map products, and speed.
- The drone's laser scanner confirms stock COLMAP is wrong (ground 9 to 26 percent too far
  away); Ziggurat SFM is within 1.7 percent on the worst scene.
- The reference poses are DJI Terra reconstructions, not independent ground truth, so small
  score differences should not be over-read. GPS draw noise alone moves AUC@5 by up to 0.33
  and AUC@1 by up to 1.7 on town flights.
- Weak point: focal length over flat ground. Town flights come out 1.7 to 1.9 percent too
  deep until a camera calibration from a hilly flight is reused (`--calib-store`).
- Not a research paper. The most publishable angle is a short technical report: "pose scores
  can disagree with laser depth", plus the negative results below.

## 3. What was built, in order

1. Sparse pipeline: GPS and time-ordered pair selection, GPS priors in BA, RADIAL lens model
   with the optical centre solved, degenerate-flight guard.
2. Dense PatchMatch MVS in C with photometric then geometric consistency, filtering, fusion.
3. Improvements: subpixel refinement (option), shadow cues (option), monocular depth prior
   (no gain), IMU priors, focal diagnostics, clock-offset check, calibration store.
4. Benchmarks against stock and tuned COLMAP, laser-scanner checks, run-to-run noise study.
5. Speed: coarse-to-fine matching, a 5x faster C matcher, SIFT profile and `--fast-sift`,
   fewer global BA runs in mapping, and tests of alternative features.
6. Viewer and usability (last stretch):
   - A single file 3D viewer (three.js) with sparse SIFT points, per image keypoints, camera
     frustums, measuring and colour modes.
   - A height map surface mesh from the dense cloud: median per cell, spike removal, hole
     filling, edge preserving smoothing.
   - An aerial shape prior: tall non green objects are snapped to rectangles, circles or
     simple polygons with planar tops. Every change is gated by an overlap and planarity test.
   - An orthophoto texture projected from the registered photos, and a north up map view.
   - `ziggurat-sfm-run photos/`: one command from a folder (or video) to the open viewer.
   - A C build that falls back to one thread and names the fix when OpenMP is missing (it
     failed on macOS before).

### Viewer results (summary)

Checked on AMtown01 only, by eye in headless Chrome with software rendering, plus automated
synthetic and browser tests. On that flight the shape prior found 69 tall non green objects:
10 rectangles, 43 polygons, 22 flat tops, 16 left alone. The orthophoto is 0.15 m per pixel
from all 80 photos. No accuracy claim is made for the surface or the orthophoto against the
laser scanner; they were not measured against it.

## 4. Results of the final speed work

| Change | Result | Decision |
|---|---|---|
| Coarse-to-fine PatchMatch | With the old matcher 27 to 44 percent faster; with the new one only 6 to 16 percent | Option (`--coarse-levels`), off |
| Faster C matcher (vectorised `source_cost`) | Matcher call 18.7 s to 3.6 s; full 10-view dense run 564 s to 115 s; nine flights: median error change at most 0.0004 m, coverage unchanged | **Default** |
| Planar prior for textureless holes | Hole diagnosis: only 0 to 4 percent of holes are textureless | Not built |
| Faster SIFT (`--fast-sift`) | 1.2 to 2.4 times faster; AMtown02 lost 0.7 AUC@5 and 3.6 AUC@1; rule failed | Option, off |
| Global BA ratio 1.5 (`--ba-ratio`) | Mapping stage 27 percent faster on AMvalley01 (307 to 223 s); nine flights within noise (largest AUC@5 change -0.16 on the three timed flights); rule passed | **Default** |
| SuperPoint or ALIKED with LightGlue instead of SIFT | AMvalley01: 54 of 80 images registered, AUC@5 35.9 and 34.7 against 88.2; 2 to 3 times slower on CPU | Rejected (2048 keypoint cap is a confound) |
| ORB instead of SIFT | AUC@5 88.3 (SIFT 88.2); laser 0.02 to 0.03 m worse; extraction 6 s against 184 s but my matcher was slow | Not adopted; only candidate for a speed option |
| AKAZE | AUC@5 87.4, laser 0.03 m worse | Rejected |
| KAZE | AUC@5 87.9, laser 0.03 m worse, 1236 s | Rejected |

Sparse time split (eight flights, mean 547 s, before the BA change): feature extraction 36
percent, matching 18, verification 3, mapping 30, final BA refinement 13.

## 5. How the claims were checked

- Accept or reject rules were written down before each experiment (kept outside the repo in
  scratch notes; the rules are quoted in results.md).
- Pose scores come with a laser-scanner check (same pair, turned pair, depth ratio) so a
  score change that the laser disagrees with is flagged.
- Test suite: 164 fast tests (`pytest -m "not slow"`, about 3.5 minutes); the full suite of
  169 tests passed at the mapping-speed commit (about 17 minutes).

## 6. Limits and caveats

- Most speed and accuracy comparisons are one run each; GPS-draw noise is documented.
- Learned-feature and ORB, AKAZE, KAZE tests used one flight (AMvalley01).
- The viewer, surface, shape prior and orthophoto were tried on one flight (AMtown01) and not
  scored against the laser. The shape prior can square off irregular buildings or flatten
  pitched roofs; `--no-shapes` turns it off. The orthophoto has no occlusion test.
- The viewer was only run in headless Chrome. Safari, Firefox and phones are untested.
- `ziggurat-sfm-run` was tested in sparse (`--quick`) mode only; the Mac compiler fallback was
  written without a Mac to test on.
- Timings vary between sessions (the same job took 564 s and 678 s on different days), so
  quoted speedups were re-timed in the same session where possible.
- `--fast-sift` and the BA ratio were not tested with the dense stage on all flights.
- Root causes of the town optical-centre drift and the valley fixed laser offset are unknown.
- SuperPoint weights carry a non-commercial licence; ALIKED (BSD), LightGlue (Apache 2.0).

## 7. Suggested next steps

1. Cut the number of matched pairs (matching is 18 percent of sparse time) and re-check
   AUC and the laser check.
2. Re-profile the dense stage now that the matcher is 5x faster.
3. A fast multithreaded C matcher for ORB, then re-test ORB on more flights as a speed option.
4. Speed or skip the final BA refinement (13 percent).
5. Snap building outlines to a shared dominant angle (true right angles on L shaped
   houses) and fit two plane roofs; add an occlusion test to the orthophoto; colour balance
   photos properly; score the surface against the laser scanner.
6. Decide before going public: licence file, removing dataset-specific paths, and whether
   to publish the technical report.

## 8. Reproducing

See [usage.md](usage.md) and [benchmarks.md](benchmarks.md). To try the viewer on your own photos: `ziggurat-sfm-run photos/`
(`--quick` for sparse only). Data is not in the repository (UAVScenes must be downloaded
separately). The benchmark runner is `benchmarks/run_benchmark.py` with named ablations.
