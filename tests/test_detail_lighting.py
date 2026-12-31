"""Material detail in the preview. A flat chip isolates the light from shadows and neighbouring surfaces."""
from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from greenware.bundle.glb import GlbNode
from greenware.bundle.read import Bundle, ReadPrimitive
from greenware.bundle.skin import GlbSkin
from greenware.view.device import SUN, camera, drawing
from greenware.view.scene import SEE_THROUGH, batch, clay_view, level_mesh


def _png(rgb):
    with BytesIO() as data:
        Image.new("RGB", (2, 2), rgb).save(data, format="PNG")
        return data.getvalue()


def _chip(*, n=(0, 0, 1), rgb=None, tangent=None, mirror=None, ao=None, strength=1., scale=1., glow=(0, 0, 0)):
    p = np.array([[-.75, -.75, 0], [.75, -.75, 0], [.75, .75, 0], [-.75, .75, 0]], dtype="f4")
    chip = batch(p, np.tile(n / np.linalg.norm(n), (4, 1)), [0, 1, 2, 0, 2, 3],
                 colour=(.33, .33, .33, 1), two_sided=True, auxiliary=False)
    chip.vertices[:, 6:8] = [[0, 0], [1, 0], [1, 1], [0, 1]]
    if mirror is not None:
        chip.vertices[:, 6 + mirror] = 1. - chip.vertices[:, 6 + mirror]
    chip.normal_image = _png(rgb) if rgb is not None else None
    chip.occlusion_image = _png(ao) if ao is not None else None
    chip.normal_scale = scale
    chip.occlusion_strength = strength
    chip.emission = glow
    if tangent is not None:
        chip.tangents = np.tile(np.asarray(tangent, dtype="f4"), (4, 1))
    return chip


@pytest.fixture
def gpu():
    with drawing("cpu") as renderer:
        yield renderer


def _pixel(gpu, chip, *, back=False):
    cam, eye = camera(np.zeros(3), [0, 0, -1 if back else 1], 4, 1)
    light, _ = camera(np.zeros(3), SUN, 4, 2)
    image = gpu.view([gpu.upload(chip)], cam, eye, light, (64, 64), shadows=False)
    return np.asarray(image.getpixel((32, 32)))


def test_plus_y_tilt_matches_a_turned_normal_on_both_sides_and_mirrored_charts(gpu):
    # Each reference normal has the intended world tilt without a map. The
    # explicit signs also exercise frames that differ from the face gradients.
    green, red = (128, 218, 218), (218, 128, 218)
    for back in (False, True):
        up = _pixel(gpu, _chip(n=(0, 1, 1)), back=back)
        down = _pixel(gpu, _chip(n=(0, -1, 1)), back=back)
        assert np.abs(up - down).mean() > 25
        # The chip has V = 0 at its foot, so the top of the picture is down there. mirror=1 stands it upright.
        for mirror, tangent in ((1, None), (None, (1, 0, 0, 1))):
            pixel = _pixel(gpu, _chip(rgb=green, mirror=mirror, tangent=tangent), back=back)
            np.testing.assert_allclose(pixel, up, atol=1)
        for mirror, tangent in ((None, None), (None, (1, 0, 0, -1))):
            pixel = _pixel(gpu, _chip(rgb=green, mirror=mirror, tangent=tangent), back=back)
            np.testing.assert_allclose(pixel, down, atol=1)
    right = _pixel(gpu, _chip(n=(1, 0, 1)))
    left = _pixel(gpu, _chip(n=(-1, 0, 1)))
    assert np.abs(left - right).mean() > 25
    np.testing.assert_allclose(_pixel(gpu, _chip(rgb=red)), right, atol=1)
    np.testing.assert_allclose(_pixel(gpu, _chip(rgb=red, mirror=0)), left, atol=1)
    np.testing.assert_allclose(_pixel(gpu, _chip(rgb=red, scale=.5)), _pixel(gpu, _chip(n=(.5, 0, 1))), atol=1)
    strong = _pixel(gpu, _chip(rgb=green, mirror=1, scale=np.finfo("f4").max))
    np.testing.assert_allclose(strong, _pixel(gpu, _chip(n=(0, 1, 0))), atol=1)


def test_disabled_flat_and_singular_inputs_keep_the_unmapped_appearance(gpu):
    plain = _pixel(gpu, _chip())
    green = (128, 218, 218)
    assert np.array_equal(_pixel(gpu, _chip(rgb=green, scale=0, ao=(0, 255, 0), strength=0)), plain)
    assert np.array_equal(_pixel(gpu, _chip(rgb=(128, 128, 255), ao=(255, 0, 0))), plain)
    assert np.array_equal(_pixel(gpu, _chip(rgb=green, tangent=(0, 0, 1, 1))), plain)
    for tangent in (None, (1, 0, 0, -1)):
        chip = _chip(rgb=green, tangent=tangent)
        chip.vertices[:, 7] = chip.vertices[:, 6]  # chart collapses to a diagonal line
        assert np.array_equal(_pixel(gpu, chip), plain)


def test_red_occlusion_attenuates_only_the_sky_and_respects_strength(gpu):
    plain = _pixel(gpu, _chip())
    occluded = _pixel(gpu, _chip(ao=(0, 255, 255)))
    partial = _pixel(gpu, _chip(ao=(0, 255, 0), strength=.75))
    assert np.all(plain > partial) and np.all(partial > occluded)
    np.testing.assert_allclose(_pixel(gpu, _chip(ao=(64, 0, 255))), partial, atol=1)
    assert np.all(occluded > 50)  # sun still reaches the front
    np.testing.assert_array_equal(_pixel(gpu, _chip(ao=(0, 255, 255)), back=True), [0, 0, 0])
    # No sun on the back. Emission survives complete sky occlusion. These
    # values fall on the constant-offset segment of the neutral tone curve.
    glow = np.array([.12, .19, .27])
    srgb = 255 * (1.055 * (glow - .04) ** (1 / 2.4) - .055)
    np.testing.assert_allclose(_pixel(gpu, _chip(ao=(0, 255, 0), glow=glow), back=True), srgb, atol=1)


def test_replaying_a_draw_keeps_its_detail_and_the_value_view_stays_unlit(gpu):
    chips = [_chip(), _chip(rgb=(128, 218, 218), tangent=(1, 0, 0, 1), ao=(255, 0, 0))]
    for chip in chips:
        chip.see_through = True
        chip.vertices[:, 14] = SEE_THROUGH
        chip.vertices[:, 11] = .75
    plain, detailed = [gpu.upload(chip) for chip in chips]

    def tile(upload, slot=-1):
        return np.asarray(gpu.tile([upload], np.zeros(3), 1., [0, 0, 1], value=(slot, 0., 1.), shadows=False))

    first = tile(detailed)
    assert np.abs(first[128, 128].astype(int) - tile(plain)[128, 128]).mean() > 10
    np.testing.assert_array_equal(first, tile(detailed))
    np.testing.assert_array_equal(tile(plain, 0), tile(detailed, 0))


def test_bundle_turns_its_tangents_with_nodes_and_skin_then_clay_strips_the_maps(tmp_path):
    chip = _chip(rgb=(128, 218, 218), tangent=(1, 0, 0, -1), ao=(32, 0, 255))
    v = chip.vertices
    turn = [0., 0., 2 ** -.5, 2 ** -.5]
    part = ReadPrimitive("tile", v[:, :3], v[:, 3:6], v[:, 6:8], {}, chip.indices.reshape(-1, 3),
                         node="flap", normal_image=chip.normal_image, occlusion_image=chip.occlusion_image,
                         tangents=chip.tangents)
    material = {"name": "tile", "normalTexture": {"index": 0}, "occlusionTexture": {"index": 1}}
    doc = {"materials": [material], "nodes": [{"children": [1]}, {"name": "flap", "rotation": turn}]}
    source = Bundle(tmp_path, {"values": {}}, [(doc, [part])], "generation")
    rotated, = level_mesh(source, 0, None, [])
    assert rotated.normal_scale == rotated.occlusion_strength == 1
    assert rotated.normal_image == chip.normal_image and rotated.occlusion_image == chip.occlusion_image
    np.testing.assert_allclose(rotated.tangents, np.tile([0, 1, 0, -1], (4, 1)), atol=1e-6)
    material["normalTexture"]["scale"] = .25
    material["occlusionTexture"]["strength"] = .7
    part.node = None
    part.joints = np.zeros((4, 4), dtype=np.uint8)
    part.weights = np.tile([1., 0., 0., 0.], (4, 1))
    bind = GlbNode("root", None, [0, 0, 0], [0, 0, 0, 1])
    source.skin = GlbSkin([bind], np.eye(4)[None], np.array([0., 1.]), np.array([[bind.rotation, turn]]))
    posed, = level_mesh(source, 0, None, [], sample=1.)
    assert posed.normal_scale == .25 and posed.occlusion_strength == .7
    np.testing.assert_allclose(posed.tangents, rotated.tangents, atol=1e-6)
    clay, = level_mesh(clay_view(source), 0, None, [], sample=1.)
    assert clay.tangents is clay.normal_image is clay.occlusion_image is None
    np.testing.assert_array_equal(clay.vertices[:, :6], posed.vertices[:, :6])
    np.testing.assert_array_equal(part.tangents, np.tile([1, 0, 0, -1], (4, 1)))
    assert part.normal_image and part.occlusion_image
