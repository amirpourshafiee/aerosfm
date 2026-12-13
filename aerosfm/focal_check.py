"""How firmly does a flight pin down the focal length?

On a near straight down flight at constant height, focal length and depth trade
off: a longer focal length with the ground farther away explains the photos
almost as well. Tilted views and changes of height break the tie. When they are
too weak, tiny errors the model does not describe (lens, timing) can move the
focal length, and every height with it, by a few percent without any sign in
the reprojection error.

focal_uncertainty() answers the question from the finished model itself: the
standard deviation of focal length that bundle adjustment would have if the
only errors were random pixel noise and random GPS noise (a linearized,
Fisher information estimate on the real cameras and point tracks). It is a
lower bound on the real error, not an estimate of it. On nine test flights the
real error was 1.7 to 1.9 percent where the bound was 0.077 to 0.158 percent,
and at most 0.8 percent where it was 0.027 percent or less.

Poses are perturbed in the world frame, x_cam = R Exp(d) (X - C), with points
eliminated by the Schur complement.
"""
import numpy as np
import pycolmap
import scipy.sparse as sp

# Above this (percent), heights should not be trusted to the percent level.
# Set from nine flights: the three that came out 1.7 to 1.9 percent too deep
# scored 0.077 to 0.158, the six within 0.8 percent scored 0.027 or less.
WEAK_FOCAL_PCT = 0.05


def _skew(v):
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return out - np.swapaxes(out, -1, -2)


def _camera_like(cam, params):
    return pycolmap.Camera(model=cam.model, width=cam.width, height=cam.height,
                           params=np.asarray(params, float))


def _observations(rec, cam_id):
    ids = sorted(i for i in rec.reg_image_ids() if rec.image(i).camera_id == cam_id)
    index = {i: k for k, i in enumerate(ids)}
    R = np.array([rec.image(i).cam_from_world().rotation.matrix() for i in ids])
    C = np.array([rec.image(i).projection_center() for i in ids])
    X, cams, pts = [], [], []
    for p in rec.points3D.values():
        track = [el.image_id for el in p.track.elements if el.image_id in index]
        if len(track) < 2:
            continue
        n = len(X)
        X.append(p.xyz)
        for image_id in track:
            cams.append(index[image_id])
            pts.append(n)
    return ids, R, C, np.array(X).reshape(-1, 3), np.array(cams, int), np.array(pts, int)


def intrinsics_covariance(rec, gps_sigma=None, refine_principal_point=True,
                          refine_extra_params=True, pixel_sigma=None, max_images=1500):
    """(indices of the free camera parameters, their covariance matrix) under the
    same assumptions as focal_uncertainty, or None when it cannot be computed.
    The covariance between focal length and optical centre says how far an
    error in the centre drags the focal length."""
    if len(rec.cameras) != 1:
        return None
    cam_id, cam = next(iter(rec.cameras.items()))
    ids, R, C, X, cams, pts = _observations(rec, cam_id)
    n_cam, n_pt = len(ids), len(X)
    if n_cam < 3 or n_pt < 10 or n_cam > max_images:
        return None
    if pixel_sigma is None:
        # mean length of a 2D Gaussian error is sigma * sqrt(pi / 2)
        pixel_sigma = max(rec.compute_mean_reprojection_error(), 0.1) / np.sqrt(np.pi / 2)

    v = X[pts] - C[cams]                                   # world offset per observation
    xc = np.einsum('nij,nj->ni', R[cams], v)              # camera frame point
    keep = xc[:, 2] > 1e-6
    v, xc, cams, pts = v[keep], xc[keep], cams[keep], pts[keep]
    n_obs = len(cams)

    # pixel derivatives with respect to the camera frame point
    h = 1e-6 * np.abs(xc[:, 2:3])
    dpx = np.empty((n_obs, 2, 3))
    for k in range(3):
        step = np.zeros(3)
        step[k] = 1.0
        plus = np.asarray(cam.img_from_cam(xc + h * step))
        minus = np.asarray(cam.img_from_cam(xc - h * step))
        dpx[:, :, k] = (plus - minus) / (2 * h)

    free = [*cam.focal_length_idxs()]
    if refine_principal_point:
        free += [*cam.principal_point_idxs()]
    if refine_extra_params:
        free += [*cam.extra_params_idxs()]
    focal_col = 0
    params = np.asarray(cam.params, float)
    dintr = np.empty((n_obs, 2, len(free)))
    for col, k in enumerate(free):
        step = 1e-5 * max(abs(params[k]), 0.1)
        hi, lo = params.copy(), params.copy()
        hi[k] += step
        lo[k] -= step
        dintr[:, :, col] = (np.asarray(_camera_like(cam, hi).img_from_cam(xc))
                            - np.asarray(_camera_like(cam, lo).img_from_cam(xc))) / (2 * step)

    Rc = R[cams]
    d_rot = dpx @ Rc @ -_skew(v)                           # (n_obs, 2, 3)
    d_center = dpx @ -Rc
    d_point = dpx @ Rc
    w = 1.0 / pixel_sigma
    n_intr = len(free)
    n_c = n_intr + 6 * n_cam
    rows = np.arange(2 * n_obs)
    obs = rows // 2
    cam_vals = np.concatenate([dintr, d_rot, d_center], axis=2).reshape(2 * n_obs, -1) * w
    cam_cols = np.concatenate([np.tile(np.arange(n_intr), (2 * n_obs, 1)),
                               n_intr + 6 * cams[obs][:, None] + np.arange(6)], axis=1)
    Jc = sp.csr_matrix((cam_vals.ravel(), (np.repeat(rows, cam_cols.shape[1]), cam_cols.ravel())),
                       shape=(2 * n_obs, n_c))
    pt_vals = d_point.reshape(2 * n_obs, 3) * w
    Jp = sp.csr_matrix((pt_vals.ravel(), (np.repeat(rows, 3),
                                          (3 * pts[obs][:, None] + np.arange(3)).ravel())),
                       shape=(2 * n_obs, 3 * n_pt))

    blocks = np.zeros((n_pt, 3, 3))
    np.add.at(blocks, pts, np.einsum('nri,nrj->nij', d_point * w, d_point * w))
    inv = np.linalg.pinv(blocks)
    r, c = np.meshgrid(np.arange(3), np.arange(3), indexing='ij')
    base = 3 * np.arange(n_pt)[:, None, None]
    Hpp_inv = sp.csr_matrix((inv.ravel(), ((base + r).ravel(), (base + c).ravel())),
                            shape=(3 * n_pt, 3 * n_pt))
    Hcp = (Jc.T @ Jp).tocsr()
    S = (Jc.T @ Jc).toarray() - (Hcp @ Hpp_inv @ Hcp.T).toarray()

    # position priors; without GPS, very weak ones that only fix the gauge
    extent = max(float(np.ptp(C, axis=0).max()), 1.0)
    pos = np.array([gps_sigma[0], gps_sigma[0], gps_sigma[1]], float) if gps_sigma \
        else np.full(3, 1e3 * extent)
    for k in range(n_cam):
        b = n_intr + 6 * k
        S[b:b + 3, b:b + 3] += np.eye(3) / 1e2               # 10 rad: gauge only
        S[b + 3:b + 6, b + 3:b + 6] += np.diag(1.0 / pos ** 2)
    try:
        cov = np.linalg.inv(S)[:n_intr, :n_intr]
    except np.linalg.LinAlgError:
        cov = np.full((n_intr, n_intr), np.inf)
    return free, cov


def focal_uncertainty(rec, gps_sigma=None, refine_principal_point=True,
                      refine_extra_params=True, pixel_sigma=None, max_images=1500):
    """Standard deviation of focal length in percent, or None when it cannot be
    computed (several cameras, too many images, too few points).

    gps_sigma: (horizontal, vertical) meters of the position priors, or None
    for a model without them. pixel_sigma defaults to the model's mean
    reprojection error converted to a per axis standard deviation."""
    out = intrinsics_covariance(rec, gps_sigma, refine_principal_point, refine_extra_params,
                                pixel_sigma, max_images)
    if out is None:
        return None
    free, cov = out
    var = cov[0, 0]
    if not np.isfinite(var) or var < 0:
        return float('inf')
    return float(100 * np.sqrt(var) / rec.cameras[next(iter(rec.cameras))].params[free[0]])


def summary(rec, gps_sigma=None, refine_principal_point=True, refine_extra_params=True,
            **kwargs):
    """Focal length standard deviation (percent) and, if the optical centre is
    free, the percent change of focal length per pixel of centre error, from
    one covariance. (None, None) when it cannot be computed."""
    out = intrinsics_covariance(rec, gps_sigma, refine_principal_point, refine_extra_params,
                                **kwargs)
    if out is None:
        return None, None
    free, cov = out
    cam = rec.cameras[next(iter(rec.cameras))]
    var = cov[0, 0]
    sigma = (float(100 * np.sqrt(var) / cam.params[free[0]])
             if np.isfinite(var) and var >= 0 else float('inf'))
    pull = None
    if refine_principal_point and np.isfinite(cov).all():
        centre = [free.index(k) for k in cam.principal_point_idxs()]
        slope = np.linalg.solve(cov[np.ix_(centre, centre)], cov[np.ix_(centre, [0])]).ravel()
        pull = [float(v) for v in 100 * slope / cam.params[free[0]]]
    return sigma, pull


def centre_pull(rec, **kwargs):
    """Percent change of focal length per pixel of error in the optical centre
    (x, y), from the covariance: how far the focal length follows the centre when
    nothing else in the images objects. None if the centre is not free."""
    out = intrinsics_covariance(rec, refine_principal_point=True, **kwargs)
    if out is None:
        return None
    free, cov = out
    cam = rec.cameras[next(iter(rec.cameras))]
    centre = [free.index(k) for k in cam.principal_point_idxs()]
    slope = np.linalg.solve(cov[np.ix_(centre, centre)], cov[np.ix_(centre, [0])]).ravel()
    return 100 * slope / cam.params[free[0]]
