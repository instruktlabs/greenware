"""Reproject a calibrated multiview paint study and relight under reserved lamps.

CPU-only demonstration. Uses OpenCV from the vision extra. No downloaded data.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from greenware.measure.delight import fuse_diffuse


H, W, R = 144, 240, 165
EXTENT = np.radians(64)
# camera yaw, light yaw, light elevation in degrees
CALIBRATION = [(-45, 34, 13), (-33, -21, 32), (-21, -57, 24), (-12, 50, 25),
               (0, -7, 8), (14, -43, 16), (23, 55, 39), (32, 22, 18), (46, -30, 30)]
RESERVED = [(-26, 9, 45), (37, -16, 12)]


def material():
    """An authored flat label with stripes, ink, varnish and a rough overprint."""
    y, x = np.indices((H, W))
    paint = np.full((H, W, 3), [.027, .208, .172], np.float32)
    clay, cream = (.73, .146, .048), (.76, .68, .45)
    paint[(y < 20) | (y > H-21)] = cream
    paint[((x+y)//4 % 2 == 0) & ((y < 13) | (y > H-14))] = clay
    cv2.circle(paint, (W//2, 49), 21, clay, -1)
    for i in range(5):
        cv2.ellipse(paint, (W//2, 51), (42+i*9, 10+i*4), -14, 12, 110, cream, 1)
    title = np.zeros((H, W), np.uint8)
    cv2.putText(title, "SOLAR", (59, 106), cv2.FONT_HERSHEY_DUPLEX, 1.06, 255, 2)
    paint[title > 0] = cream
    rough = np.where((y < 20) | (y > H-21), .72, .36+.07*np.sin(x*.082))
    rough[paint[..., 0] > .7] = .56
    return paint, rough.astype(np.float32)


def encode(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.rint(255*np.where(rgb <= .0031308, 12.92*rgb,
                                1.055*rgb**(1/2.4)-.055)).astype(np.uint8)


def decode(image):
    x = image.astype(np.float32)/255
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


def response(theta, rough, shot, ambient, key):
    """Lambert response and additive dielectric GGX with Schlick Fresnel."""
    view, sun, elevation = np.radians(shot)
    nv = np.maximum(.001, np.cos(theta-view))
    nl = np.maximum(0., np.cos(theta-sun)*np.cos(elevation))
    vh = np.sqrt((1+np.cos(view-sun)*np.cos(elevation))*.5)
    nh = np.clip((nv+nl)/(2*vh), 0., 1.)
    a2 = rough**4
    d_pi = a2/(1+nh**2*(a2-1))**2

    def smith(c):
        return 2*c/(c+np.sqrt(a2+(1-a2)*c*c))

    spec = d_pi*smith(nv)*smith(nl)*(.04+.96*(1-vh)**5)/(4*nv)
    return ambient + nl[..., None]*key, spec[..., None]*key


def remap(field, x, y):
    return cv2.remap(field, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def observation(paint, rough, shot, index, density):
    """Render a cylindrical strip to an orthographic sensor and pull it back."""
    rng = np.random.default_rng(733+index)
    ambient = np.array([.123, .141, .154])
    key = np.array([.89, .8, .72])*(.95+.15*np.cos(index*2.4))
    # Two known matte gray patches, one shaded and one normal to the lamp.
    black, white = decode(encode(.48*np.stack((ambient, ambient+key))))/.48
    yaw = np.radians(shot[0])
    radius = R*density
    sy, sx = np.indices((H, 2*radius+1))
    theta = np.arcsin((sx-radius)/radius)+yaw
    uv = (theta/EXTENT+1)*W/2-.5
    gain, gloss = response(theta, remap(rough, uv, sy), shot, ambient, key)
    # Missing from the fitted illumination model, like an untracked light flag.
    shadow = np.abs(uv-((index*71)%W)-.18*(sy-H//2)) < 8
    direct = remap(paint, uv, sy)*(gain-ambient)+gloss
    rgb = remap(paint, uv, sy)*ambient+direct*np.where(shadow[..., None], .09, 1.)
    sensor = encode(rgb+rng.normal(0., .001, rgb.shape))

    y, x = np.indices((H, W))
    angle = ((x+.5)*2/W-1)*EXTENT
    facing = np.cos(angle-yaw)
    pos = radius+radius*np.sin(angle-yaw)
    # Approximate roughness from a coarsely quantized material pass.
    predicted = np.rint(rough*12)/12
    gain, spec = response(angle, predicted, shot, black, white-black)
    weight = np.where(facing > .45, facing, 0.)
    sampled = remap(decode(sensor), pos, y)
    # Exclude an entire filter footprint if any contributing sample clipped.
    clipped = remap((sensor.max(axis=-1) == 255).astype(np.float32), pos, y) > 0
    weight[clipped] = 0
    return sampled, gain, spec, weight, sensor


def estimate(paint, rough, density):
    rows = [observation(paint, rough, shot, i, density) for i, shot in enumerate(CALIBRATION)]
    rgb, gain, spec, conf = (np.stack([row[i] for row in rows]).astype(np.float32)
                             for i in range(4))
    weight = conf[..., None]
    raw = (rgb*weight).sum(axis=0)/weight.sum(axis=0)
    least = (rgb*gain*weight).sum(axis=0)/(gain**2*weight).sum(axis=0)
    result = {}
    diagnostics = {}
    for name, known in (("robust", None), ("calibrated", spec)):
        out = fuse_diffuse(rgb, gain, confidence=conf, specular=known)
        result[name] = out
        diagnostics[name] = out.diagnostics
    return {"raw": raw, "least_squares": np.clip(least, 0, 1),
            **{name: out.albedo for name, out in result.items()}}, result, diagnostics, rows


def metrics(a, b, mask):
    delta = (a-b)[mask]
    return dict(rmse=float(np.sqrt(np.mean(delta**2))),
                p95=float(np.percentile(np.abs(delta), 95)))


def write(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(path)


def tile(name, rgb):
    image = np.zeros((H+30, W, 3), np.uint8)
    image[:H] = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    cv2.putText(image, name, (6, H+20), cv2.FONT_HERSHEY_SIMPLEX, .47, (225, 225, 225), 1, cv2.LINE_AA)
    return image


def run(dest, density=1):
    if density not in (1, 3):
        raise ValueError('Use horizontal sample density 1 or 3')
    dest.mkdir(parents=True, exist_ok=False)
    paint, rough = material()
    maps, result, diag, rows = estimate(paint, rough, density)
    common = (result["calibrated"].confidence > 0) & (result["robust"].confidence > 0)
    board = [[tile(f"Sensor {i+1}", rows[i][-1]) for i in (0, 4, 8)]
             + [tile("Roughness", np.repeat((255*rough).astype(np.uint8)[..., None], 3, axis=2)),
                tile("Confidence", encode(np.repeat(result["calibrated"].confidence[..., None], 3, axis=2)))]]
    # Evaluate every method on exactly the same surface. Blank unsupported areas.
    chart = np.diff(paint, axis=1)
    edge = (np.max(abs(chart), axis=-1) > .2) & common[:, :-1] & common[:, 1:]
    signal = np.mean(abs(chart[edge]))
    measures = {}
    strips = [tile("Authored diffuse", encode(paint))]
    for name, albedo in maps.items():
        a = np.where(common[..., None], albedo, 0.)
        measures[name] = dict(diffuse=metrics(albedo, paint, common),
                              edge_ratio=float(np.mean(abs(np.diff(a, axis=1)[edge]))/signal),
                              heldout=[])
        strips.append(tile(name, encode(a)))
        np.save(dest/(name+".npy"), albedo, allow_pickle=False)
    board.append(strips)
    np.save(dest/"confidence.npy", result["calibrated"].confidence, allow_pickle=False)
    # Holdouts appear here for the first time. Keep the original roughness on all.
    sy, sx = np.indices((H, 2*R+1))
    for i, shot in enumerate(RESERVED):
        theta = np.arcsin((sx-R)/R)+np.radians(shot[0])
        x = (theta/EXTENT+1)*W/2-.5
        gain, gloss = response(theta, remap(rough, x, sy), shot,
                               np.array([.09, .09, .09]), np.array([.68, .83, .99]))
        mask = (x >= 0) & (x <= W-1) & (remap(common.astype(np.float32), x, sy) > .999)
        truth = remap(paint, x, sy)*gain+gloss
        strips = [tile(f"New light {i+1}", encode(truth*mask[..., None]))]
        for name, albedo in maps.items():
            pred = remap(albedo, x, sy)*gain+gloss
            measures[name]["heldout"].append(dict(**metrics(pred, truth, mask), pixels=int(mask.sum())))
            strips.append(tile(name, encode(pred*mask[..., None])))
        board.append(strips)
    view = np.vstack([np.hstack(strip) for strip in board])
    footer = np.full((40, view.shape[1], 3), 27, np.uint8)
    title = (f"Horizontal sampling {density}x   |   {common.mean():.2%} common chart   |   "
             "Black = excluded from scoring   |   Preview crops scaled to fit")
    cv2.putText(footer, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .57, (225, 225, 225), 1, cv2.LINE_AA)
    write(dest/"review.png", np.vstack([view, footer]))
    write(dest/"common.png", np.repeat(common[..., None].astype(np.uint8)*255, 3, axis=2))
    report = dict(calibration=CALIBRATION, heldout=RESERVED, angles="camera yaw, key yaw, key elevation (degrees)",
                  shared_coverage=float(common.mean()), density=density, diagnostics=diag, metrics=measures)
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--density", type=int, choices=(1, 3), default=1,
                        help="Horizontal camera samples per reference sensor pixel")
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.density), indent=2))
