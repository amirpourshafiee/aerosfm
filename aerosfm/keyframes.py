"""Pick reconstruction frames from drone video.

A new keyframe is wanted once the image has moved far enough (parallax) since
the previous one. Instead of taking the first frame past that point, the
sharpest frame in a short window after it is chosen, which avoids motion blur.
"""
import pathlib

import cv2
import numpy as np

_SMALL = 640


def _small_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    s = _SMALL / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def sharpness(gray):
    """Variance of the Laplacian: higher means sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class _Tracker:
    """Median optical flow from a reference frame, as a fraction of width."""

    def __init__(self, gray):
        self.prev = gray
        pts = cv2.goodFeaturesToTrack(gray, 400, 0.01, 8)
        self.start = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
        self.cur = self.start.copy()
        self.total = len(self.start)

    def step(self, gray):
        if len(self.cur) == 0:
            return np.inf
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
            self.prev, gray, self.cur.reshape(-1, 1, 2).astype(np.float32), None,
            winSize=(21, 21), maxLevel=3)
        keep = ok.ravel() == 1
        self.start, self.cur, self.prev = self.start[keep], nxt.reshape(-1, 2)[keep], gray
        if len(self.cur) < max(20, 0.25 * self.total):
            return np.inf                       # tracking lost: force a keyframe
        return float(np.median(np.linalg.norm(self.cur - self.start, axis=1)) / gray.shape[1])


def select_keyframes(video_path, out_dir, min_shift=0.08, window=5, jpeg_quality=95):
    """Write keyframes to out_dir. Returns [(file name, seconds, frame index)]."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    chosen, tracker, pending, index = [], None, [], 0

    def emit(best):
        score, i, frame, gray = best
        name = f"frame_{i:06d}.jpg"
        cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        chosen.append((name, i / fps, i))
        return gray

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = _small_gray(frame)
        if tracker is None:
            pending.append((sharpness(gray), index, frame, gray))
        else:
            if tracker.step(gray) >= min_shift or pending:
                pending.append((sharpness(gray), index, frame, gray))
        if len(pending) >= window:
            best = max(pending, key=lambda p: p[0])
            gray_kf = emit(best)
            tracker = _Tracker(gray_kf)
            for _, i, _, g in pending:
                if i > best[1]:
                    tracker.step(g)      # chain flow up to the newest frame
            pending = []
        index += 1
    cap.release()
    if pending:
        emit(max(pending, key=lambda p: p[0]))
    return chosen
