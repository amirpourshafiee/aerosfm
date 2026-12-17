"""Local features and matching, written into a COLMAP database.

Two complementary detectors are merged per image: SIFT (Scale Invariant Feature
Transform, very precise localization) and ALIKED with the LightGlue matcher
(learned, far more robust to viewpoint and lighting change).
"""
import pathlib
import shutil

import cv2
import numpy as np
import pycolmap

# ALIKED reports pixel centers at integer coordinates, COLMAP at half integers.
_PIXEL_OFFSET = 0.5


def extract_sift(db_path, image_dir, names, camera_model="SIMPLE_RADIAL",
                 max_image_size=1600, max_features=8192, first_octave=-1):
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    opts = pycolmap.FeatureExtractionOptions()
    opts.max_image_size = max_image_size
    opts.sift.max_num_features = max_features
    opts.sift.first_octave = first_octave        # -1 doubles the image first: slow, finer scales
    pycolmap.extract_features(db_path, image_dir, image_names=list(names),
                              camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=opts,
                              device=pycolmap.Device.cpu)


def sift_cache_name(camera_model, max_image_size, max_features=8192, first_octave=-1):
    """File name of the reusable SIFT database. Default settings keep the old name, so
    caches made before these options existed are still found."""
    tag = ("" if max_features == 8192 else f"_f{max_features}") + \
          ("" if first_octave == -1 else f"_o{first_octave}")
    return f"sift_{camera_model}_{max_image_size}{tag}.db"


def write_pairs_file(path, names, pairs):
    pathlib.Path(path).write_text(
        "".join(f"{names[i]} {names[j]}\n" for i, j in sorted(pairs)))


def match_sift(db_path, pairs_path):
    opts = pycolmap.FeatureMatchingOptions()
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = str(pairs_path)
    pycolmap.match_image_pairs(db_path, matching_options=opts, pairing_options=pairing,
                               device=pycolmap.Device.cpu)


class Learned:
    """ALIKED keypoints and LightGlue matching on the CPU or a GPU."""

    def __init__(self, max_keypoints=2048, max_image_size=1600, device="cpu", kind="aliked"):
        import torch
        import lightglue

        self.torch, self.device, self.size = torch, device, max_image_size
        if kind == "superpoint":
            self.extractor = lightglue.SuperPoint(max_num_keypoints=max_keypoints,
                                                  detection_threshold=0.0005)
        else:
            self.extractor = lightglue.ALIKED(max_num_keypoints=max_keypoints,
                                              detection_threshold=0.01)
        self.extractor = self.extractor.eval().to(device)
        self.matcher = lightglue.LightGlue(features=kind).eval().to(device)

    def extract(self, path):
        from lightglue.utils import load_image

        with self.torch.inference_mode():
            return self.extractor.extract(load_image(path).to(self.device), resize=self.size)

    def match(self, a, b):
        with self.torch.inference_mode():
            out = self.matcher({"image0": a, "image1": b})
        return out["matches"][0].cpu().numpy().astype(np.uint32).reshape(-1, 2)


class BinaryFeatures:
    """ORB, AKAZE or KAZE keypoints, matched by Hamming distance (L2 for KAZE)
    (ratio test 0.8 and mutual check). Coordinates are returned in full image pixels
    with COLMAP's half pixel convention."""

    def __init__(self, kind, max_keypoints=8192, max_image_size=1600, ratio=0.8):
        if kind == "orb":
            self.detector = cv2.ORB_create(nfeatures=max_keypoints)
        elif kind == "akaze":
            self.detector = cv2.xfeatures2d_AKAZE.create(threshold=0.0002)
        elif kind == "kaze":
            self.detector = cv2.xfeatures2d_KAZE.create(threshold=0.0003)
        else:
            raise ValueError(kind)
        self.max_keypoints, self.size, self.ratio = max_keypoints, max_image_size, ratio
        # KAZE descriptors are floating point (64 values), the others are bits.
        self.matcher = cv2.BFMatcher(cv2.NORM_L2 if kind == "kaze" else cv2.NORM_HAMMING)

    def extract(self, path):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        scale = min(1.0, self.size / max(gray.shape))
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        kps, desc = self.detector.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            return {"keypoints": np.zeros((0, 2), np.float32),
                    "descriptors": np.zeros((0, 32), np.uint8)}
        order = np.argsort([-k.response for k in kps])[:self.max_keypoints]
        xy = np.array([kps[i].pt for i in order], np.float32) / scale + _PIXEL_OFFSET
        return {"keypoints": xy, "descriptors": desc[order]}

    def match(self, a, b):
        da, db = a["descriptors"], b["descriptors"]
        if len(da) < 2 or len(db) < 2:
            return np.zeros((0, 2), np.uint32)
        fwd = self.matcher.knnMatch(da, db, k=2)
        back = self.matcher.match(db, da)
        out = []
        for pair in fwd:
            if len(pair) < 2 or pair[0].distance >= self.ratio * pair[1].distance:
                continue
            if back[pair[0].trainIdx].trainIdx == pair[0].queryIdx:
                out.append((pair[0].queryIdx, pair[0].trainIdx))
        return np.array(out, np.uint32).reshape(-1, 2)


def build_database(work_dir, image_dir, names, pairs, detectors=("sift",),
                   camera_model="RADIAL", max_image_size=1600, cache=None,
                   timings=None, max_features=8192, first_octave=-1):
    """Create work_dir/database.db with merged keypoints, raw matches and
    verified two view geometries. Returns its path.

    cache: directory for reusable per detector results, so that ablation runs
    over the same images do not repeat feature extraction and matching."""
    import time

    work_dir = pathlib.Path(work_dir)
    cache = pathlib.Path(cache or work_dir / "cache")
    work_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    timings = timings if timings is not None else {}
    pairs_path = work_dir / "pairs.txt"
    write_pairs_file(pairs_path, names, pairs)

    # SIFT database (also provides the image and camera tables).
    base = cache / sift_cache_name(camera_model, max_image_size, max_features, first_octave)
    start = time.time()
    if not base.exists():
        extract_sift(base, image_dir, names, camera_model, max_image_size, max_features,
                     first_octave)
    timings["sift_extract"] = time.time() - start

    with pycolmap.Database.open(base) as db:
        ids = {im.name: im.image_id for im in db.read_all_images()}
    missing = [n for n in names if n not in ids]
    if missing:
        raise RuntimeError(f"images missing from database: {missing[:3]}")

    keypoints = {n: [] for n in names}
    matches = {p: [] for p in pairs}
    offsets = {n: 0 for n in names}

    def add(block_kp, block_matches):
        for (i, j), m in block_matches.items():
            if len(m):
                matches[(i, j)].append(m + np.array([offsets[names[i]], offsets[names[j]]],
                                                    np.uint32))
        for n in names:
            keypoints[n].append(block_kp[n])
            offsets[n] += len(block_kp[n])

    if "sift" in detectors:
        start = time.time()
        with pycolmap.Database.open(base) as db:
            todo = {(i, j) for i, j in pairs
                    if not db.exists_matches(ids[names[i]], ids[names[j]])}
        if todo:
            todo_path = work_dir / "pairs_sift_todo.txt"
            write_pairs_file(todo_path, names, todo)
            match_sift(base, todo_path)
        timings["sift_match"] = time.time() - start
        with pycolmap.Database.open(base) as db:
            kp = {n: np.asarray(db.read_keypoints(ids[n]))[:, :2].astype(np.float32)
                  for n in names}
            found = {}
            for i, j in pairs:
                if db.exists_matches(ids[names[i]], ids[names[j]]):
                    found[(i, j)] = np.asarray(
                        db.read_matches(ids[names[i]], ids[names[j]]), np.uint32).reshape(-1, 2)
        add(kp, found)

    for kind in [d for d in detectors if d in ("aliked", "superpoint")]:
        import torch

        start = time.time()
        learned = Learned(max_image_size=max_image_size, kind=kind)
        feats = {}
        for n in names:
            f = cache / f"{kind}_{max_image_size}_{n}.pt"
            if not f.exists():
                torch.save(learned.extract(pathlib.Path(image_dir) / n), f)
            feats[n] = torch.load(f, weights_only=True)
        timings[f"{kind}_extract"] = time.time() - start
        start = time.time()
        found = {}
        for i, j in sorted(pairs):
            f = cache / (f"lg_{max_image_size}_{names[i]}__{names[j]}.npy" if kind == "aliked" else f"lg_{kind}_{max_image_size}_{names[i]}__{names[j]}.npy")
            if not f.exists():
                np.save(f, learned.match(feats[names[i]], feats[names[j]]))
            found[(i, j)] = np.load(f)
        timings[f"{kind}_lightglue_match"] = time.time() - start
        add({n: feats[n]["keypoints"][0].numpy().astype(np.float32) + _PIXEL_OFFSET
             for n in names}, found)

    for kind in [d for d in detectors if d in ("orb", "akaze", "kaze")]:
        import pickle

        start = time.time()
        binary = BinaryFeatures(kind, max_image_size=max_image_size)
        feats = {}
        for n in names:
            f = cache / f"{kind}_{max_image_size}_{n}.pkl"
            if not f.exists():
                f.write_bytes(pickle.dumps(binary.extract(pathlib.Path(image_dir) / n)))
            feats[n] = pickle.loads(f.read_bytes())
        timings[f"{kind}_extract"] = time.time() - start
        start = time.time()
        found = {}
        for i, j in sorted(pairs):
            f = cache / f"{kind}_match_{max_image_size}_{names[i]}__{names[j]}.npy"
            if not f.exists():
                np.save(f, binary.match(feats[names[i]], feats[names[j]]))
            found[(i, j)] = np.load(f)
        timings[f"{kind}_match"] = time.time() - start
        add({n: feats[n]["keypoints"] for n in names}, found)

    out = work_dir / "database.db"
    shutil.copy(base, out)
    with pycolmap.Database.open(out) as db:
        db.clear_keypoints()
        db.clear_descriptors()
        db.clear_matches()
        db.clear_two_view_geometries()
        for n in names:
            db.write_keypoints(ids[n], np.concatenate(keypoints[n]))
        for (i, j), blocks in matches.items():
            if blocks:
                db.write_matches(ids[names[i]], ids[names[j]], np.concatenate(blocks))
    start = time.time()
    pycolmap.verify_matches(out, pairs_path)
    timings["verify"] = time.time() - start
    return out


def thumbnail_descriptors(path, size=640, count=800):
    """SIFT descriptors of a small copy, for picking image pairs without GPS."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    scale = min(1.0, size / max(gray.shape))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, desc = cv2.SIFT_create(count).detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((1, 128), np.float32)
    return desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-9)
