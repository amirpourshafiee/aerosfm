"""Models without GPS must come out the right way up (cameras looking down, -z)."""
import numpy as np
import pytest

from ziggurat_sfm import mapping


class _Rot:
    def __init__(self, R):
        self.R = np.asarray(R, float)

    def matrix(self):
        return self.R


class _Pose:
    def __init__(self, R):
        self.rotation = _Rot(R)


class _Image:
    has_pose = True

    def __init__(self, view_dir):
        z = np.asarray(view_dir, float)
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 1.0, 0.0], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
        self.R = np.stack([x, np.cross(z, x), z])          # cam_from_world rotation

    def cam_from_world(self):
        return _Pose(self.R)


class _Rec:
    def __init__(self, dirs):
        self.images = {i: _Image(d) for i, d in enumerate(dirs)}
        self.sim = None

    def transform(self, sim):
        self.sim = sim

    def mean_dir_after(self):
        Rs = np.asarray(self.sim.rotation.matrix()) if self.sim is not None else np.eye(3)
        return Rs @ np.mean([im.R.T @ [0, 0, 1] for im in self.images.values()], axis=0)


@pytest.mark.parametrize("dirs", [[(0, 0, 1)] * 3, [(0.1, 0, 1), (0, 0.1, 1), (-0.1, 0, 1)], [(1, 0, 1)] * 2])
def test_model_looking_up_the_z_axis_is_turned_to_look_down(dirs):
    rec = _Rec(dirs)
    angle, mode = mapping.orient_up(rec)
    assert mode == "nadir"
    assert angle > 40
    m = rec.mean_dir_after()
    m /= np.linalg.norm(m)
    assert np.allclose(m, [0, 0, -1], atol=1e-6)


def test_model_already_looking_down_is_left_alone():
    rec = _Rec([(0, 0, -1)] * 3)
    assert mapping.orient_up(rec)[0] == 0.0 and rec.sim is None


def test_rotation_is_proper_and_keeps_scale():
    rec = _Rec([(0, 0, 1)] * 2)
    mapping.orient_up(rec)
    Rs = np.asarray(rec.sim.rotation.matrix())
    assert np.allclose(Rs @ Rs.T, np.eye(3)) and np.isclose(np.linalg.det(Rs), 1.0)
    assert np.isclose(rec.sim.scale, 1.0)


class _Pt:
    def __init__(self, xyz):
        self.xyz = np.asarray(xyz, float)


def _cam(R):
    """Image whose cam_from_world rotation is R (rows are the camera axes in the world)."""
    im = _Image((0, 0, 1))
    im.R = np.asarray(R, float)
    return im


def _scene(points, cams, tilt_deg=0.0):
    """Cameras held upright (image up = world +z) looking at the horizon, then the whole scene is
    turned by a random-looking rotation to mimic the arbitrary frame of a model without GPS."""
    rec = _Rec([(0, 0, 1)])
    rec.images = {i: _cam(R) for i, R in enumerate(cams)}
    rec.points3D = {i: _Pt(p) for i, p in enumerate(points)}
    return rec


def _upright_cam(look):
    z = np.asarray(look, float) / np.linalg.norm(look)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                      # image down
    return np.stack([x, y, z])


def _rot(axis, deg):
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def test_side_on_scene_is_oriented_by_the_image_up_direction():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(300, 3)) * [5, 5, 5]                 # a blob, not a plane
    looks = [(1, 0.2 * k, 0) for k in (-1, 0, 1)]
    cams = [_upright_cam(l) for l in looks]
    turn = _rot([1.0, 0.0, 0.0], 70)                            # the model frame is tilted 70 degrees
    rec = _scene(pts @ turn.T, [R @ turn.T for R in cams])
    up, mode = mapping.estimate_up(rec)
    assert mode == "upright"
    assert np.allclose(up, turn @ np.array([0, 0, 1.0]), atol=0.05)


def test_oblique_view_of_flat_ground_uses_the_plane_normal():
    rng = np.random.default_rng(2)
    pts = np.c_[rng.uniform(-50, 50, 400), rng.uniform(-50, 50, 400), rng.normal(0, 0.1, 400)]
    cams = [_upright_cam((1, 0.1 * k, -0.8)) for k in (-1, 0, 1)]   # forward-looking, 38 degrees down
    turn = _rot([0.0, 1.0, 0.0], 110)
    rec = _scene(pts @ turn.T, [R @ turn.T for R in cams])
    up, mode = mapping.estimate_up(rec)
    assert mode == "oblique"
    assert np.allclose(up, turn @ np.array([0, 0, 1.0]), atol=0.05)


def test_nadir_view_of_flat_ground_is_still_nadir():
    rng = np.random.default_rng(3)
    pts = np.c_[rng.uniform(-50, 50, 400), rng.uniform(-50, 50, 400), rng.normal(0, 0.1, 400)]
    cams = [_upright_cam((0.02 * k, 0.01, -1)) for k in (-1, 0, 1)]
    rec = _scene(pts, cams)
    up, mode = mapping.estimate_up(rec)
    assert mode == "nadir" and up[2] > 0.99


def test_view_option_overrides_auto():
    rng = np.random.default_rng(3)
    pts = np.c_[rng.uniform(-50, 50, 400), rng.uniform(-50, 50, 400), rng.normal(0, 0.1, 400)]
    rec = _scene(pts, [_upright_cam((0.02 * k, 0.01, -1)) for k in (-1, 0, 1)])
    assert mapping.estimate_up(rec, "upright")[1] == "upright"


def test_view_note_only_cautions_when_auto_picked_nadir():
    from ziggurat_sfm import mapping
    assert "--view upright" in mapping.view_note("auto", "nadir")
    assert mapping.view_note("nadir", "nadir") is None
    assert mapping.view_note("auto", "oblique") is None
    assert mapping.view_note("auto", "upright") is None


def test_height_note_only_for_a_nadir_flight_that_solved_its_own_focal_length():
    from ziggurat_sfm import mapping
    assert "ziggurat-sfm-calibrate" in mapping.height_note("nadir", True)
    assert mapping.height_note("nadir", False) is None          # a held or calibrated lens
    assert mapping.height_note("oblique", True) is None
