"""Small, original interchange fixtures, independent of third-party data."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation
from greenware.motion import Skeleton
from greenware.motion.soma import kimodo, motionbricks

NAMES = ["Hips", "LeftArm", "LeftForeArm", "RightArm", "RightForeArm",
         "LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
PARENTS = [-1, 0, 1, 0, 3, 0, 5, 0, 7]
OFFSETS = np.array([[0., 1, 0], [.2, .5, 0], [.3, 0, 0], [-.2, .5, 0], [-.3, 0, 0],
                    [.1, -1, 0], [0, 0, .1], [-.1, -1, 0], [0, 0, .1]])


def fixture():
    ref = np.column_stack((OFFSETS, np.tile([0., 0., 0., 1.], (9, 1))))
    ref[1, 3:] = Rotation.from_euler("X", 25, degrees=True).as_quat()
    poses = np.stack([ref, ref])
    basis = Rotation.from_euler("X", 90, degrees=True)
    poses[:, 0, 3:] = basis.as_quat()
    poses[:, 0, :3] = basis.apply([[0, 1, 0], [0, 1, 1]])
    poses[1, 1, 3:] = (Rotation.from_euler("Z", 90, degrees=True) *
                       Rotation.from_quat(ref[1, 3:])).as_quat()
    return dict(poses=poses, reference_local_transforms=ref, joint_names=NAMES,
                parent_indices=PARENTS, sample_rate=30, model_to_runtime=np.r_[np.zeros(3), basis.as_quat()],
                foot_contacts=np.zeros((2, 4)))


def test_npz_reference_and_omitted_ancestor(tmp_path):
    path = tmp_path / "lift.npz"
    np.savez(path, **fixture())
    take = motionbricks(path)
    rig = Skeleton(("hip", "elbow"), (None, "hip"), [[0, 2, 0], [1, 3, 0]])
    clip = take.channels(rig, {"hip": "Hips", "elbow": "LeftForeArm"})
    np.testing.assert_allclose(clip["translations"]["hip"][1], [0, 0, 2], atol=1e-9)
    r = Rotation.from_quat(clip["rotations"]["elbow"])
    np.testing.assert_allclose(r.apply([1, 0, 0]), [[1, 0, 0], [0, 1, 0]], atol=1e-9)
    assert take.contacts.shape == (2, 4)
    with pytest.raises(ValueError, match="Missing source"):
        take.channels(rig, {"hip": "Hips", "elbow": "missing"})


@pytest.mark.parametrize("key,value", [("parent_indices", [-1] + [4]*8),
                                        ("sample_rate", 0), ("foot_contacts", np.zeros((3, 4))),
                                        ("model_to_runtime", np.zeros(7))])
def test_reject_invalid_archive(tmp_path, key, value):
    path = tmp_path / "wrong.npz"
    np.savez(path, **{**fixture(), key: value})
    with pytest.raises(ValueError):
        motionbricks(path)


def test_bvh_root_and_euler_order(tmp_path):
    def joint(i):
        offset = " ".join(str(x) for x in 100 * OFFSETS[i])
        child = "".join(joint(j) for j, p in enumerate(PARENTS) if p == i)
        channels = "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" if i == 0 else "0"
        return f"JOINT {NAMES[i]} {{ OFFSET {offset} CHANNELS {channels} {child} }}"
    source = ("HIERARCHY ROOT Root { OFFSET 0 0 0 CHANNELS 0 " + joint(0) +
              "} MOTION Frames: 2 Frame Time: .04\n0 100 0 0 0 0\n0 100 50 90 90 0")
    path = tmp_path / "turn.bvh"
    path.write_text(source)
    take = kimodo(path)
    np.testing.assert_allclose(take.hips[1], [0, 1, .5])
    np.testing.assert_allclose(take.world_delta[1, 2] @ [0, 0, 1], [1, 0, 0], atol=1e-9)
    path.write_text(source.replace("Frames: 2", "Frames: 3"))
    with pytest.raises(ValueError, match="motion data"):
        kimodo(path)


def test_imported_turn_survives_bundle_and_axis_change(workspace):
    from greenware import read
    from helpers.three_ways import sdk

    path = workspace / "turn.npz"
    np.savez(path, **fixture())
    basis = [[1,0,0], [0,0,-1], [0,1,0]]
    rig = Skeleton(("root", "arm"), (None, "root"), [[0,0,1], [0,0,1.3]])
    keys = motionbricks(path).channels(rig, {"root":"Hips", "arm":"LeftArm"}, basis=basis)
    source = """from greenware import Asset, tube

def build(p):
    a = Asset("pivot")
    root = a.bone("root", at=(0,0,1), length=.3)
    arm = a.bone("arm", on=root, length=.3)
    a.part(tube(.3, radius=.04), material="steel", group="stem", on=root)
    a.part(tube(.3, radius=.03), material="orange", group="lever", on=arm)
    a.clip("turn", **%r)
    return a
""" % keys
    result = sdk("build", program="programs/pivot.gw.py", text=source)
    assert "error" not in result, result
    asset = read(result["bundle"])
    actual = Skeleton.from_built(asset)
    np.testing.assert_allclose(actual.pivots, rig.pivots, atol=1.e-6)
    expected = rig.pose({"arm": Rotation.from_euler("Y", -90, degrees=True).as_matrix()},
                        {"root": [0,-1,0]})
    np.testing.assert_allclose(asset.pose("turn", 1/30), expected, atol=1.e-6)
