"""Pictures of a still GLB: which primitive each pixel shows, and one box for the shadows of two files."""
import numpy as np
import pytest

from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.bundle.still import read_still
from greenware.view.camera import axes, direction, in_gltf
from greenware.view.pictures import draw_views
from test_still_glb import glbs  # noqa: F401 a fixture

SIZE = (240, 180)


def camera(name="front_right", away=1.4, **lens):
    toward = direction(name)
    view = in_gltf({"eye": (toward * away).tolist(), "target": [0., 0., 0.], "up": [0., 0., 1.]})
    return {**view, "size": list(SIZE), "ground": False, **(lens or {"fov_deg": 40})}


def seen(entry, kind="<u2", key="owners"):
    return np.frombuffer(entry[key], kind).reshape(SIZE[1], SIZE[0], -1).squeeze()


def cast(bundle, view, pixels):
    """The nearest front face behind each pixel's middle, worked out without the renderer."""
    right, up, back = axes(view["eye"], view["target"], view["up"])
    x, y = ((pixels + .5) / SIZE * 2 - 1).T * [[1], [-1]]
    if "fov_deg" in view:
        half = np.tan(np.radians(view["fov_deg"] / 2))
        rays = x[:, None] * half * SIZE[0] / SIZE[1] * right + y[:, None] * half * up - back
        starts = np.broadcast_to(np.asarray(view["eye"], float), rays.shape)
    else:
        half = view["ortho_height"] / 2
        starts = np.asarray(view["eye"]) + x[:, None] * half * SIZE[0] / SIZE[1] * right + y[:, None] * half * up
        rays = np.broadcast_to(-back, starts.shape)
    nearest, owner = np.full(len(pixels), np.inf), np.zeros(len(pixels), int)
    materials = bundle.levels[0][0]["materials"]
    for number, (primitive, material) in enumerate(zip(bundle.levels[0][1], materials), start=1):
        a, b, c = primitive.positions[primitive.indices].transpose(1, 0, 2)
        for i, (start, ray) in enumerate(zip(starts, rays)):
            across = np.cross(b - a, c - a)
            facing = -across @ ray
            with np.errstate(all="ignore"):
                far = ((start - a) * across).sum(axis=1) / facing
                hit = start + far[:, None] * ray
                inside = np.min([(np.cross(q - p, hit - p) * across).sum(axis=1)
                                 for p, q in ((a, b), (b, c), (c, a))], axis=0) >= 0
            front = facing > 0 if not material.get("doubleSided") else facing != 0
            depths = far[inside & front & (far > 0)]
            if len(depths) and depths.min() < nearest[i]:
                nearest[i], owner[i] = depths.min(), number
    return owner


@pytest.mark.parametrize("lens", [{"fov_deg": 40}, {"ortho_height": .9}])
def test_each_pixel_names_the_primitive_a_ray_meets(glbs, lens):  # noqa: F811
    doc, binary = parse_glb(glbs["solids"])
    doc["nodes"].append({"name": "mirror", "mesh": 0, "scale": [-1, 1, 1], "translation": [0, 0, -.4]})
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    doc["materials"][1]["doubleSided"] = True
    bundle, placed, _ = read_still(pack_glb(doc, binary))
    view = camera(**lens)
    (drawn,) = draw_views(bundle, views=[{**view, "owners": True}])["views"]
    owners = seen(drawn)
    assert set(np.unique(owners)) == {0, 1, 2, 3, 4} and len(placed) == 4
    # Away from the outlines, where the picture and the ray may round to different sides of an edge.
    flat = np.ones(owners.shape, bool)
    for axis in (0, 1):
        for step in (-1, 1):
            flat &= np.roll(owners, step, axis) == owners
    rng = np.random.default_rng(4)
    rows = [rng.permutation(np.argwhere(flat & (owners == number)))[:40] for number in range(5)]
    pixels = np.concatenate(rows)[:, ::-1]
    np.testing.assert_array_equal(cast(bundle, view, pixels), owners[pixels[:, 1], pixels[:, 0]])


def test_one_box_draws_an_unchanged_part_the_same(glbs):  # noqa: F811
    doc, binary = parse_glb(glbs["solids"])
    doc["nodes"].append({"name": "far", "mesh": 0, "translation": [-9, 0, 0]})  # past the model, out of the frame
    before, _, _ = read_still(glbs["solids"])
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    after, _, _ = read_still(pack_glb(doc, binary))
    points = np.concatenate([p.positions for p in after.levels[0][1]])
    box = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]

    def picture(bundle, **more):
        (entry,) = draw_views(bundle, views=[{**camera(), **more}])["views"]
        return seen(entry, "u1", "rgb"), entry["near"], entry["far"]

    alone, shared, both = picture(before), picture(before, box=box), picture(after)
    np.testing.assert_array_equal(shared[0], both[0])
    assert shared[1:] == pytest.approx(both[1:]) and both[2] > 2 * alone[2]
    assert (alone[0] != both[0]).any()  # the shadows are coarser, which a comparison would show as a change
