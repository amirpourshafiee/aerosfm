# 3D viewer

Every run writes `viewer.html` next to the results (skip it with `--no-viewer`). It is one
file: double click it, or run `ziggurat-sfm-view result/`. It needs no server and no internet.

```
ziggurat-sfm-view result/                     # open a folder written by Ziggurat SFM
ziggurat-sfm-view result/ --images photos/    # embed the photos (needed if the run has no inputs.json)
ziggurat-sfm-view model/sparse --dense dense.ply -o scene.html --no-open
ziggurat-sfm-view result/ --no-surface        # points only; --surface-cells N sets the mesh detail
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
  almost orthographic top view like a web map. Each photo is depth tested against the surface
  (a coarse depth buffer including building walls), so ground behind a building no longer takes
  roof colour from steep views; holes the survey encloses (up to about 15 m across) are textured
  from the photos, and ground no photo sees is inpainted. Limits: the test works on the height
  grid, so overhangs and tree crowns count as solid, ground that every photo's test calls hidden
  falls back to the untested blend (noisy roofs), there is no full colour balancing, and the
  border outside the survey stays empty. `--no-ortho` skips it, `--ortho-size PX` sets the texture size (3072 default).
- **Walk (first person view)**: press V or the Walk button, then click the surface to stand an
  observer there; it faces the way the bird view was looking. Drag to look around, **double click
  the ground** (a ring shows where) to glide there and turn towards it, W A S D or the arrow keys
  to move (Shift is faster), the wheel zooms, Esc leaves. The eye sits at an adjustable height
  above the surface grid (default 1.7 m, slider in the View section). A **minimap** at the bottom
  right shows the orthophoto, the observer and its field of view; click or drag on it to jump.
  Limits: the surface is a height map from above, so walls are stretched slopes and the view
  from the ground is rough (nothing under roofs or trees, no facade detail); it is a way to
  get a feel for the scene, not a street view capture.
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
`ziggurat_sfm/viewer/src`, rebuilt with `ziggurat_sfm/viewer/build.sh` (needs node); the built file
is committed so a normal install does not need node.
