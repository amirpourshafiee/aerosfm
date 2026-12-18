"""Sparse reconstruction: solve camera poses and 3D points from the database."""
import pathlib
import shutil

import numpy as np
import pycolmap

from .georef import apply_sim3, robust_sim3


def _largest(models):
    if not models:
        return None
    return max(models.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))


def run_global(db_path, image_dir, out_dir, seed=0, refine_focal_length=True):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db_copy = out / "database.db"          # the global mapper recalibrates in place
    shutil.copy(db_path, db_copy)
    opts = pycolmap.GlobalPipelineOptions()
    opts.random_seed = seed
    opts.mapper.bundle_adjustment.refine_focal_length = refine_focal_length
    return _largest(pycolmap.global_mapping(db_copy, image_dir, out, opts))


def run_incremental(db_path, image_dir, out_dir, use_priors=False, seed=0,
                    refine_principal_point=False, refine_focal_length=True,
                    refine_extra_params=True, global_ba_ratio=1.1):  # 1.1 is COLMAP's own default
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.random_seed = seed
    opts.use_prior_position = use_priors
    opts.use_robust_loss_on_prior_position = use_priors
    opts.ba_refine_principal_point = refine_principal_point
    opts.ba_refine_focal_length = refine_focal_length
    opts.ba_refine_extra_params = refine_extra_params
    # A full bundle adjustment runs each time the model grows by this factor
    # (images or points). Ziggurat SFM's pipeline passes 1.5, see Config.
    opts.ba_global_frames_ratio = global_ba_ratio
    opts.ba_global_points_ratio = global_ba_ratio
    return _largest(pycolmap.incremental_mapping(db_path, image_dir, out, opts))


def camera_poses(rec):
    """name -> (R_camera_from_world, center)."""
    out = {}
    for image_id in rec.reg_image_ids():
        im = rec.image(image_id)
        cfw = im.cam_from_world()
        out[im.name] = (cfw.rotation.matrix(), np.array(im.projection_center()))
    return out


def georeference(rec, priors):
    """Robustly move the model into the GPS frame. priors: name -> ENU."""
    poses = camera_poses(rec)
    names = [n for n in poses if n in priors]
    if len(names) < 3:
        return False
    s, R, t = robust_sim3(np.array([poses[n][1] for n in names]),
                          np.array([priors[n] for n in names]))
    rec.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(R), t))
    return True


def estimate_up(rec, view="auto"):
    """World direction that is up, and the mode used, for a model with no GPS or gravity.
    nadir: the cameras look straight down at the ground, so up is opposite to the mean viewing
    direction. upright: the cameras are held the right way up (side-on, street level, oblique), so
    up is the mean image-up direction. auto: a flat scene seen within 25 degrees of its normal is
    nadir; a flat scene seen at a steeper angle is oblique and up is the plane normal on the side
    of the image-up direction; anything not flat is upright. A flat wall seen face-on looks the
    same as a nadir survey, so pass view="upright" for those."""
    views, ups = [], []
    for im in rec.images.values():
        if im.has_pose:
            R = np.asarray(im.cam_from_world().rotation.matrix())
            views.append(R.T @ np.array([0.0, 0.0, 1.0]))
            ups.append(R.T @ np.array([0.0, -1.0, 0.0]))
    if not views:
        return None, view
    d = np.mean(views, axis=0)
    u = np.mean(ups, axis=0)
    d = d / max(np.linalg.norm(d), 1e-12)
    un = np.linalg.norm(u)
    u = u / un if un > 1e-9 else None
    if view == "nadir" or (view == "auto" and not hasattr(rec, "points3D")):
        return -d, "nadir"
    if view == "upright":
        return (u if u is not None else -d), "upright"
    n, a0, frac = _dominant_plane(rec)
    if n is None:
        return -d, "nadir"
    if frac >= 0.2:                                         # a plane holds a fifth of the points
        tilt = np.degrees(np.arccos(min(abs(n @ d), 1.0)))
        if tilt < 25.0 or u is None:
            return -d, "nadir"
        side = _camera_side(rec, n, a0)                     # the cameras are above the ground
        if side == 0.0:
            side = n @ u
        return (n if side >= 0 else -n), "oblique"
    return (u if u is not None else -d), "upright"


def view_note(requested, mode):
    """A caution when the automatic choice cannot be told from the other one, else None. A flat
    wall seen face-on and a nadir survey look the same to the geometry, so the model may be
    turned the wrong way up when auto picks nadir."""
    if requested == "auto" and mode == "nadir":
        return ("the view was guessed as nadir (looking straight down). A flat wall seen face-on looks "
                "the same; if this is not an aerial survey, rerun with --view upright.")
    return None


def height_note(mode, focal_refined):
    """A caution for heights from a straight down flight whose focal length was solved from the
    flight itself. The focal length and the heights trade off, and the guard on the tilt spread
    can miss an error of about 2 percent, so a height here is good to a few percent at best."""
    if mode == "nadir" and focal_refined:
        return ("heights from a single straight down flight rest on a focal length solved from the "
                "flight itself, which can be off by 2 percent or more without any warning. Measure "
                "the lens once with ziggurat-sfm-calibrate and pass it with --camera for survey use.")
    return None


def _dominant_plane(rec):
    """(normal, point on it, fraction of the sparse points on it) of the largest plane."""
    from .ground import fit_plane
    if not len(rec.points3D):
        return None, None, 0.0
    pts = np.array([p.xyz for p in rec.points3D.values()], float)
    return fit_plane(pts, iterations=200, sample=20000)


def _camera_side(rec, n, a0):
    """Mean signed height of the camera centres over the plane (0.0 when they are unknown)."""
    try:
        C = [-(np.asarray(im.cam_from_world().rotation.matrix()).T @ np.asarray(im.cam_from_world().translation))
             for im in rec.images.values() if im.has_pose]
        return float(np.mean([(c - a0) @ n for c in C]))
    except (AttributeError, TypeError):
        return 0.0


def orient_up(rec, view="auto"):
    """Without GPS the model keeps the frame of the first camera, so z points where that camera
    looks and everything that assumes z up (the surface, the orthophoto, the viewer) breaks.
    Rotate the model, by the smallest rotation, so estimate_up's direction becomes +z.
    Returns (angle turned in degrees, mode used); the angle is 0 when it was already right."""
    up, mode = estimate_up(rec, view)
    if up is None:
        return 0.0, mode
    up = up / np.linalg.norm(up)
    target = np.array([0.0, 0.0, 1.0])
    c = float(np.clip(up @ target, -1.0, 1.0))
    angle = float(np.degrees(np.arccos(c)))
    if angle < 1.0:
        return 0.0, mode
    axis = np.cross(up, target)
    if np.linalg.norm(axis) < 1e-9:                       # exactly upside down: turn about x
        axis = np.array([1.0, 0.0, 0.0])
    axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(np.radians(angle)) * K + (1 - c) * (K @ K)
    rec.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(R), np.zeros(3)))
    return angle, mode


def write_pose_priors(db_path, priors, sigma):
    """sigma: (horizontal, vertical) GPS standard deviation in meters."""
    cov = np.diag([sigma[0] ** 2, sigma[0] ** 2, sigma[1] ** 2])
    with pycolmap.Database.open(db_path) as db:
        db.clear_pose_priors()
        for im in db.read_all_images():
            if im.name not in priors:
                continue
            prior = pycolmap.PosePrior()
            prior.corr_data_id = im.data_id
            prior.position = np.asarray(priors[im.name], float)
            prior.position_covariance = cov
            prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
            db.write_pose_prior(prior)


def bundle_adjust(rec, db_path=None, priors_used=False, max_iterations=50,
                  refine_principal_point=False, refine_focal_length=True,
                  refine_extra_params=True):
    """Joint refinement of cameras and points, optionally anchored to GPS."""
    options = pycolmap.BundleAdjustmentOptions()
    options.print_summary = False
    options.refine_principal_point = refine_principal_point
    options.refine_focal_length = refine_focal_length
    options.refine_extra_params = refine_extra_params
    options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    options.ceres.solver_options.max_num_iterations = max_iterations
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in rec.reg_image_ids():
        config.add_image(image_id)
    if priors_used:
        with pycolmap.Database.open(db_path) as db:
            priors = db.read_all_pose_priors()
        prior_options = pycolmap.PosePriorBundleAdjustmentOptions()
        prior_options.ceres.prior_position_loss_function_type = pycolmap.LossFunctionType.CAUCHY
        adjuster = pycolmap.create_pose_prior_bundle_adjuster(
            options, prior_options, config, priors, rec)
    else:
        config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
        adjuster = pycolmap.create_default_bundle_adjuster(options, config, rec)
    adjuster.solve()
    rec.update_point_3d_errors()


def filter_observations(rec, max_error):
    """Drop observations above max_error pixels, behind the camera, or in
    tracks shorter than two. Returns the number removed."""
    removed = 0
    for pid in list(rec.point3D_ids()):
        if pid not in rec.points3D:
            continue
        point = rec.point3D(pid)
        bad = []
        for el in point.track.elements:
            im = rec.image(el.image_id)
            proj = im.project_point(point.xyz)
            if proj is None or np.linalg.norm(proj - im.points2D[el.point2D_idx].xy) > max_error:
                bad.append((el.image_id, el.point2D_idx))
        if not bad:
            continue
        removed += len(bad)
        if point.track.length() - len(bad) < 2:
            rec.delete_point3D(pid)
        else:
            for image_id, idx in bad:
                rec.delete_observation(image_id, idx)
    return removed


def heading_spread(rec):
    """How differently the cameras are turned: 0 when every image x axis points
    the same way, close to 1 for opposing flight lines or an orbit."""
    x = [rec.image(i).cam_from_world().rotation.matrix()[0] for i in rec.reg_image_ids()]
    return 1.0 - float(np.linalg.norm(np.mean(x, axis=0)))


def tilt_spread(rec):
    """RMS angle in degrees between the optical axes and their mean.

    Near zero means a perfectly straight down (or one direction) flight, where
    focal length and depth trade off exactly: images cannot tell them apart."""
    z = np.array([rec.image(i).cam_from_world().rotation.matrix()[2]
                  for i in rec.reg_image_ids()])
    mean = z.mean(axis=0)
    mean /= np.linalg.norm(mean)
    return float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip(z @ mean, -1, 1)) ** 2))))


def set_focal_length(db_path, focal_px):
    """Store a known focal length (full resolution pixels) as the camera prior."""
    with pycolmap.Database.open(db_path) as db:
        for cam in db.read_all_cameras():
            params = np.array(cam.params)
            params[list(cam.focal_length_idxs())] = focal_px
            cam.params = params
            cam.has_prior_focal_length = True
            db.update_camera(cam)


def set_camera_params(db_path, params):
    """Store a full known calibration (in the order of the database's camera
    model, full resolution pixels)."""
    with pycolmap.Database.open(db_path) as db:
        for cam in db.read_all_cameras():
            if len(params) != len(cam.params):
                raise ValueError(f"camera model {cam.model.name} takes {len(cam.params)} "
                                 f"parameters, got {len(params)}")
            cam.params = np.asarray(params, float)
            cam.has_prior_focal_length = True
            db.update_camera(cam)


def intrinsics(rec):
    """(focal, cx, cy) in pixels of the (single) camera."""
    K = np.array(next(iter(rec.cameras.values())).calibration_matrix())
    return np.array([K[0, 0], K[0, 2], K[1, 2]])


def plausible_intrinsics(rec):
    """Reject self calibrations that ran away: optical centre more than 10% of
    the image away from the middle, or a focal length no drone lens has."""
    cam = next(iter(rec.cameras.values()))
    f, cx, cy = intrinsics(rec)
    return bool(abs(cx - cam.width / 2) <= 0.1 * cam.width
                and abs(cy - cam.height / 2) <= 0.1 * cam.height
                and 0.3 <= f / max(cam.width, cam.height) <= 4.0)


def triangulate_again(rec, db_path, image_dir, out_dir, seed=0):
    """Rebuild every 3D point from the database matches with the current
    cameras, which brings back tracks that a wrong lens model had rejected."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.random_seed = seed
    return pycolmap.triangulate_points(rec, db_path, image_dir, out, clear_points=True,
                                       options=opts, refine_intrinsics=False)


def refine(rec, db_path, image_dir, work_dir, priors=None, rounds=3, retriangulate=True,
           refine_principal_point=False, seed=0, tolerance=0.002, filter_px=4.0,
           refine_focal_length=True, refine_extra_params=True):
    """Triangulate, bundle adjust and filter until the camera stops changing.

    priors (name -> ENU) anchors the adjustment to GPS. Returns (rec, history);
    rec may be a new object."""
    history = []
    previous = intrinsics(rec)
    for k in range(rounds):
        if retriangulate:
            rec = triangulate_again(rec, db_path, image_dir,
                                    pathlib.Path(work_dir) / f"round_{k}", seed)
            if priors:
                georeference(rec, priors)
        # A tight threshold would mostly discard image corners, the observations
        # that constrain lens distortion, so stay at COLMAP's 4 pixels.
        adjust = dict(refine_principal_point=refine_principal_point,
                      refine_focal_length=refine_focal_length,
                      refine_extra_params=refine_extra_params)
        bundle_adjust(rec, db_path, bool(priors), **adjust)
        removed = filter_observations(rec, filter_px)
        rec.update_point_3d_errors()
        bundle_adjust(rec, db_path, bool(priors), **adjust)
        state = intrinsics(rec)
        history.append({"observations": rec.compute_num_observations(),
                        "reprojection_px": rec.compute_mean_reprojection_error(),
                        "removed": removed, "focal_px": state[0],
                        "cx_px": state[1], "cy_px": state[2]})
        if np.abs(state - previous).max() <= tolerance * state[0]:
            break
        previous = state
    return rec, history
