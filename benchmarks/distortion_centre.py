"""Can the lens distortion centre, set free of the optical centre, explain the
focal length error on weak flights?

    python benchmarks/distortion_centre.py data/AMtown01 runs/AMtown01/ziggurat_sfm/sparse

COLMAP's camera models put the centre of lens distortion at the optical centre.
This file has a small bundle adjustment of its own whose camera lets the two
differ:

    x_n = X_c[:2] / X_c[2];  c = (dx, dy) / f;  v = x_n - c
    x_d = c + v (1 + k1 |v|^2 + k2 |v|^4);  pixel = f x_d + (cx, cy)

With dx = dy = 0 it is COLMAP's RADIAL model, and with the distortion centre
locked it reproduces COLMAP's own adjustment (same focal length and laser depth
ratio). Levenberg Marquardt with the points eliminated (Schur complement), soft
L1 loss on pixel errors (scale 1 px, as COLMAP) and quadratic GPS priors.

Result on the test flights (see docs/results.md): the freed distortion centre lands
12 to 43 px from the optical centre, differently on every flight, and does not
fix the focal length. The hypothesis is rejected.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

NI = 7          # f, cx, cy, k1, k2, dx, dy


def skew(v):
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return out - np.swapaxes(out, -1, -2)


def exp_so3(d):
    th = np.linalg.norm(d, axis=-1)[..., None, None]
    K = skew(d)
    small = th < 1e-12
    th = np.where(small, 1.0, th)
    a, b = np.sin(th) / th, (1 - np.cos(th)) / th ** 2
    return np.eye(3) + np.where(small, 1.0, a) * K + np.where(small, 0.5, b) * K @ K


def distort(xn, intr):
    f, cx, cy, k1, k2, dx, dy = intr.T if intr.ndim == 2 else intr
    c = np.stack([dx / f, dy / f], -1) * np.ones_like(xn)
    v = xn - c
    r2 = (v ** 2).sum(-1, keepdims=True)
    k1 = np.reshape(k1, (-1, 1)) if np.ndim(k1) else k1
    k2 = np.reshape(k2, (-1, 1)) if np.ndim(k2) else k2
    xd = c + v * (1 + k1 * r2 + k2 * r2 * r2)
    f = np.reshape(f, (-1, 1)) if np.ndim(f) else f
    return f * xd + np.stack([cx, cy], -1) * np.ones_like(xn)


def project_cam(xc, intr):
    return distort(xc[..., :2] / xc[..., 2:], intr)


class Problem:
    def __init__(self, intr, R, C, X, cams, pts, xy, priors, prior_sigma):
        self.intr, self.R, self.C, self.X = intr.astype(float), R.copy(), C.copy(), X.copy()
        self.cams, self.pts, self.xy = cams, pts, xy
        self.priors = priors                      # (n_cam, 3) or None
        self.w_prior = 1 / np.array([prior_sigma[0], prior_sigma[0], prior_sigma[1]], float)

    def residuals(self, intr=None, R=None, C=None, X=None):
        intr = self.intr if intr is None else intr
        R = self.R if R is None else R
        C = self.C if C is None else C
        X = self.X if X is None else X
        xc = np.einsum('nij,nj->ni', R[self.cams], X[self.pts] - C[self.cams])
        return project_cam(xc, intr) - self.xy

    def cost(self, r=None):
        r = self.residuals() if r is None else r
        s2 = (r ** 2).sum(1)
        c = (2 * (np.sqrt(1 + s2) - 1)).sum()
        if self.priors is not None:
            c += (((self.C - self.priors) * self.w_prior) ** 2).sum()
        return 0.5 * c

    def jacobians(self, free):
        """Per observation 2x(7), 2x6 pose (d, C), 2x3 point, by central differences."""
        n = len(self.cams)
        Rc, v = self.R[self.cams], self.X[self.pts] - self.C[self.cams]
        intr = np.tile(self.intr, (n, 1))

        def proj(intr_, d, dC, dX):
            Rn = Rc @ exp_so3(d) if d is not None else Rc
            vv = v + (dX if dX is not None else 0) - (dC if dC is not None else 0)
            return project_cam(np.einsum('nij,nj->ni', Rn, vv), intr_)

        Ji = np.zeros((n, 2, NI))
        for k in np.flatnonzero(free):
            h = 1e-6 * max(abs(self.intr[k]), 1.0) if k < 3 else 1e-7 * max(abs(self.intr[k]), 1.0)
            if k >= 5:
                h = 1e-3
            a, b = intr.copy(), intr.copy()
            a[:, k] += h
            b[:, k] -= h
            Ji[:, :, k] = (proj(a, None, None, None) - proj(b, None, None, None)) / (2 * h)
        Jpose = np.zeros((n, 2, 6))
        Jpt = np.zeros((n, 2, 3))
        for k in range(3):
            e = np.zeros((n, 3))
            e[:, k] = 1e-7
            Jpose[:, :, k] = (proj(intr, e, None, None) - proj(intr, -e, None, None)) / 2e-7
            e[:, k] = 1e-4
            Jpose[:, :, 3 + k] = (proj(intr, None, e, None) - proj(intr, None, -e, None)) / 2e-4
            Jpt[:, :, k] = (proj(intr, None, None, e) - proj(intr, None, None, -e)) / 2e-4
        return Ji, Jpose, Jpt

    def step(self, free, lam):
        r = self.residuals()
        s2 = (r ** 2).sum(1)
        w = 1 / np.sqrt(np.sqrt(1 + s2))[:, None]          # sqrt of soft L1 weight
        rw = r * w
        Ji, Jpose, Jpt = self.jacobians(free)
        Ji, Jpose, Jpt = Ji * w[:, :, None], Jpose * w[:, :, None], Jpt * w[:, :, None]
        n_cam, n_pt, n = len(self.C), len(self.X), len(self.cams)
        nc = NI + 6 * n_cam
        rows = np.arange(2 * n)
        obs = rows // 2
        cam_cols = np.concatenate([np.tile(np.arange(NI), (2 * n, 1)),
                                   NI + 6 * self.cams[obs][:, None] + np.arange(6)], 1)
        cam_vals = np.concatenate([Ji, Jpose], 2).reshape(2 * n, -1)
        Jc = sp.csr_matrix((cam_vals.ravel(), (np.repeat(rows, NI + 6), cam_cols.ravel())),
                           shape=(2 * n, nc))
        Jp = sp.csr_matrix((Jpt.reshape(2 * n, 3).ravel(),
                            (np.repeat(rows, 3), (3 * self.pts[obs][:, None] + np.arange(3)).ravel())),
                           shape=(2 * n, 3 * n_pt))
        b = rw.ravel()
        Hcc = (Jc.T @ Jc).toarray()
        gc = Jc.T @ b
        gp = Jp.T @ b
        blocks = np.zeros((n_pt, 3, 3))
        np.add.at(blocks, self.pts, np.einsum('nri,nrj->nij', Jpt, Jpt))
        if self.priors is not None:
            for k in range(n_cam):
                base = NI + 6 * k + 3
                Hcc[base:base + 3, base:base + 3] += np.diag(self.w_prior ** 2)
                gc[base:base + 3] += self.w_prior ** 2 * (self.C[k] - self.priors[k])
        fixed = np.flatnonzero(~np.r_[free, np.ones(6 * n_cam, bool)])
        Hcc[fixed, :] = 0
        Hcc[:, fixed] = 0
        Hcc[fixed, fixed] = 1
        gc[fixed] = 0
        mask = np.ones(nc)
        mask[fixed] = 0
        Hcp = (sp.diags(mask) @ (Jc.T @ Jp)).tocsr()
        blocks_d = blocks + lam * (blocks * np.eye(3) + 1e-9 * np.eye(3))
        inv = np.linalg.inv(blocks_d)
        rr, cc = np.meshgrid(np.arange(3), np.arange(3), indexing='ij')
        base = 3 * np.arange(n_pt)[:, None, None]
        Hinv = sp.csr_matrix((inv.ravel(), ((base + rr).ravel(), (base + cc).ravel())),
                             shape=(3 * n_pt, 3 * n_pt))
        A = Hcc + lam * np.diag(np.diag(Hcc))
        S = A - (Hcp @ Hinv @ Hcp.T).toarray()
        rhs = -gc + Hcp @ (Hinv @ gp)
        dc = np.linalg.solve(S, rhs)
        dp = Hinv @ (-gp - Hcp.T @ dc)
        return dc, dp.reshape(-1, 3)

    def apply(self, dc, dp):
        n_cam = len(self.C)
        intr = self.intr + dc[:NI]
        poses = dc[NI:].reshape(n_cam, 6)
        R = self.R @ exp_so3(poses[:, :3])
        C = self.C + poses[:, 3:]
        X = self.X + dp
        return intr, R, C, X

    def solve(self, free, iterations=40, log=None):
        lam = 1e-4
        cost = self.cost()
        for it in range(iterations):
            dc, dp = self.step(free, lam)
            intr, R, C, X = self.apply(dc, dp)
            r = self.residuals(intr, R, C, X)
            old = (self.intr, self.R, self.C, self.X)
            self.intr, self.R, self.C, self.X = intr, R, C, X
            new = self.cost(r)
            if new < cost:
                done = (cost - new) < 1e-7 * cost
                cost, lam = new, max(lam / 3, 1e-8)
                if log:
                    log(it, cost, self.intr)
                if done:
                    break
            else:
                self.intr, self.R, self.C, self.X = old
                lam *= 10
                if lam > 1e4:
                    break
        return cost

    def rms(self):
        r = self.residuals()
        return float(np.sqrt((r ** 2).sum(1).mean()))


def depth_ratio(prob, names, scans, max_px=3.0, min_points=50):
    """As benchmarks/lidar_pose_check.depth_ratio, with this camera model."""
    ratios = []
    for k, name in enumerate(names):
        if name not in scans:
            continue
        sel = prob.cams == k
        if not sel.any():
            continue
        X = prob.X[prob.pts[sel]]
        xc = (X - prob.C[k]) @ prob.R[k].T
        laser = scans[name].points
        laser = laser[laser[:, 2] > 0.5]
        pix = project_cam(laser, prob.intr)
        ok = np.isfinite(pix).all(1)
        dist, idx = cKDTree(pix[ok]).query(prob.xy[sel], distance_upper_bound=max_px)
        hit = np.isfinite(dist)
        if hit.sum() >= min_points:
            ratios.append(np.median(xc[hit, 2] / laser[ok][idx[hit], 2]))
    return float(np.median(ratios)) if ratios else None


def problem_from_model(rec, priors=None, sigma=(2.0, 4.0)):
    """(Problem, image names) from a finished one camera RADIAL model.
    priors: name -> position, in the model's frame."""
    cam = next(iter(rec.cameras.values()))
    ids = sorted(rec.reg_image_ids())
    names = [rec.image(i).name for i in ids]
    index = {i: k for k, i in enumerate(ids)}
    R = np.array([rec.image(i).cam_from_world().rotation.matrix() for i in ids])
    C = np.array([rec.image(i).projection_center() for i in ids])
    X, cams, pts, xy = [], [], [], []
    for p in rec.points3D.values():
        n = len(X)
        X.append(p.xyz)
        for el in p.track.elements:
            cams.append(index[el.image_id])
            pts.append(n)
            xy.append(rec.image(el.image_id).points2D[el.point2D_idx].xy)
    P = None if priors is None else np.array([priors[n] for n in names])
    prob = Problem(np.r_[np.asarray(cam.params, float)[:5], 0.0, 0.0], R, C, np.array(X),
                   np.array(cams), np.array(pts), np.array(xy, float), P, sigma)
    return prob, names


LOCKED = np.array([1, 1, 1, 1, 1, 0, 0], bool)
FREE = np.ones(NI, bool)


def main():
    import argparse
    import pathlib
    import sys

    import pycolmap

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import lidar_pose_check as judge
    from ziggurat_sfm import mapping
    from run_benchmark import load_scene

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=pathlib.Path)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--rtk", action="store_true", help="accurate GPS instead of consumer GPS")
    args = ap.parse_args()
    _, _, _, gps, rtk = load_scene(args.data, gps_seed=0)
    priors, sigma = (rtk, (0.03, 0.05)) if args.rtk else (gps, (2.0, 4.0))
    rec = pycolmap.Reconstruction(str(args.model))
    mapping.georeference(rec, priors)
    prob, names = problem_from_model(rec, priors, sigma)
    scans = judge.load_scans(args.data, names)
    start = (prob.intr.copy(), prob.R.copy(), prob.C.copy(), prob.X.copy())
    for label, free in (("distortion centre locked", LOCKED), ("distortion centre free", FREE)):
        prob.intr, prob.R, prob.C, prob.X = [a.copy() for a in start]
        prob.solve(free, iterations=60)
        f, cx, cy, k1, k2, dx, dy = prob.intr
        print(f"{label:26s} f {f:.1f} centre ({cx:.1f}, {cy:.1f}) distortion centre "
              f"({cx + dx:.1f}, {cy + dy:.1f}) rms {prob.rms():.4f} px "
              f"depth {depth_ratio(prob, names, scans):.4f}")


if __name__ == "__main__":
    main()
