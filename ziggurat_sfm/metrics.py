"""Camera pose accuracy metrics.

AUC is the Area Under the Curve of the fraction of image pairs whose relative
pose error is below a threshold, integrated from 0 to that threshold. ATE is the
Absolute Trajectory Error: camera position error after one global similarity fit.
"""
import numpy as np

from .georef import apply_sim3, umeyama


def _angle(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def relative_pose_errors(est, gt, max_pairs=20000, seed=0, baselines=None):
    """est and gt map name -> (R_cam_from_world, center). Every gt name missing
    from est counts as 180 degrees wrong, so failures are not hidden.

    Returns (rotation_error_deg, translation_direction_error_deg) arrays."""
    names = sorted(gt)
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    if len(pairs) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[k] for k in sorted(pick)]
    rot, trn = np.empty(len(pairs)), np.empty(len(pairs))
    for k, (i, j) in enumerate(pairs):
        a, b = names[i], names[j]
        if a not in est or b not in est:
            rot[k] = trn[k] = 180.0
            continue
        (Ra, ca), (Rb, cb) = est[a], est[b]
        (Ga, ga), (Gb, gb) = gt[a], gt[b]
        rot[k] = _angle(Rb @ Ra.T, Gb @ Ga.T)
        de, dg = Ra @ (cb - ca), Ga @ (gb - ga)
        ne, ng = np.linalg.norm(de), np.linalg.norm(dg)
        if ng < 1e-9:
            trn[k] = 0.0
        elif ne < 1e-12:
            trn[k] = 180.0
        else:
            trn[k] = np.degrees(np.arccos(np.clip(de @ dg / (ne * ng), -1.0, 1.0)))
    return rot, trn


def pose_auc(errors, thresholds=(1, 3, 5)):
    """Exact area under the recall curve, in percent, for each threshold."""
    e = np.sort(np.asarray(errors, float))
    out = {}
    for t in thresholds:
        # Integral of recall(x) over [0, t] is the mean of max(t - error, 0).
        out[t] = float(100.0 * np.clip(t - e, 0.0, None).mean() / t)
    return out


def ate(est, gt):
    """RMSE (root mean square error) of centers after Sim3 alignment, over the
    registered images, in gt units."""
    names = sorted(set(est) & set(gt))
    if len(names) < 3:
        return float("nan")
    src = np.array([est[n][1] for n in names])
    dst = np.array([gt[n][1] for n in names])
    s, R, t = umeyama(src, dst)
    return float(np.sqrt(((apply_sim3(s, R, t, src) - dst) ** 2).sum(axis=1).mean()))


def evaluate_poses(est, gt):
    rot, trn = relative_pose_errors(est, gt)
    auc = pose_auc(np.maximum(rot, trn))
    return {
        "registered": len(set(est) & set(gt)),
        "total": len(gt),
        "auc@1": auc[1],
        "auc@3": auc[3],
        "auc@5": auc[5],
        "median_rot_deg": float(np.median(rot)),
        "median_tdir_deg": float(np.median(trn)),
        "ate_rmse": ate(est, gt),
    }
