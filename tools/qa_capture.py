"""Construct a synthetic instrument with a stalled needle and inspect its replay."""
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image, ImageDraw

from greenware import qa_run


def stripe(side, t, *, candidate=False):
    # A displaced lacquer stripe with a small local bend on the right.
    x = 192 + (38 if side else 54) * t
    y = 232 - 12*t*t
    if candidate:
        y += 2 + 4*math.exp(-((t-.40)/.17)**2)
    return [x, y]


def guides(side, angle):
    """Project guides from the reference design independently of the trial."""
    t = math.radians(angle)
    rx = 86 if side else 121
    tip = [round(192+rx*.72*math.sin(t)), round(144-121*.72*math.cos(t))]
    heel = [round(192+rx*.068*math.sin(t-math.radians(95))),
            round(144-121*.068*math.cos(t-math.radians(95)))]
    edge = [[a+f*(b-a) for a, b in zip(heel, tip)] for f in np.linspace(.22, .68, 24)]
    return dict(stripe=dict(feature="ridge", guide=[stripe(side, t) for t in np.linspace(-1, 1, 55)],
                            direction=[0, 1], radius=9, width=2.5),
                needle=dict(feature="rise", guide=edge, width=1.5, radius=6))


def dial(root, prefix, angle, *, side, candidate):
    """The image and three diagnostic buffers share exact pixel coordinates."""
    image = Image.new("RGB", (384, 288), "#142029" if side else "#1c2938")
    labels = Image.new("L", image.size)
    draw, ids = ImageDraw.Draw(image), ImageDraw.Draw(labels)
    x, y = 192, 144
    rx, ry = (86, 121) if side else (121, 121)

    def point(degrees, radius):
        t = math.radians(degrees)
        return (round(x+rx*radius*math.sin(t)), round(y-ry*radius*math.cos(t)))

    ring = [x-rx, y-ry, x+rx, y+ry]
    ids.ellipse(ring, fill=1)
    draw.ellipse(ring, fill="#192b32", outline="#9d9283", width=6)
    for i in range(-120, 121, 10):
        major = i % 30 == 0
        draw.line([point(i, .73 if major else .8), point(i, .88)], "#c8d7d7", 4 if major else 2)
    draw.text((x, y+ry*.5), "BAR", anchor="mm", fill="#bcd5d0", font_size=16)
    # Leave a small intentional gap so interpolated sites lose support.
    for lo, hi in ((-1, -.63), (-.45, 1)):
        points = [tuple(map(round, stripe(side, t, candidate=candidate))) for t in np.linspace(lo, hi, 128)]
        ids.line(points, 4, 2)
        draw.line(points, "#a4d3d0", 2)
    tip = point(angle, .72)
    needle = [tip, point(angle-95, .068), point(angle+180, .22), point(angle+95, .068)]
    ids.polygon(needle, 2)
    draw.polygon(needle, "#fca650" if candidate else "#de7341")
    cap = [x-10, y-10, x+10, y+10]
    ids.ellipse(cap, 3)
    draw.ellipse(cap, "#bdc8c8", outline="#597b80", width=3)
    if side:
        image = Image.fromarray((np.asarray(image)*[.78, .91, 1.]).astype(np.uint8))
    depth = np.array([0, 1000, 975, 958, 1000], np.uint16)[np.asarray(labels)]
    face = [210, 127, 225] if side else [127, 127, 255]
    normals = np.array([[127]*3, face, [170, 160, 243], [127, 200, 224], face], np.uint8)[np.asarray(labels)]
    for suffix, im in [("", image), ("-ids", labels), ("-depth", Image.fromarray(depth)),
                       ("-normal", Image.fromarray(normals)), ("-mask", labels.point(lambda x: 255 if x else 0))]:
        im.save(root/f"{prefix}{suffix}.png")
    return tip


def main():
    Path("out").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="qa-dial-", dir="out"))
    views = []
    for side in (False, True):
        for tick in range(5):
            frame = tick*4
            name = f"{'side' if side else 'front'}-{frame:02}"
            step = 1 if side and tick == 2 else tick
            a, b = name+"-a", name+"-b"
            ref = dial(root, a, -42+21*tick, side=side, candidate=False)
            measured = dial(root, b, -42+21*step, side=side, candidate=True)
            views.append(dict(name=name, camera="oblique" if side else "front",
                              light="cool" if side else "neutral", pose=f"step {tick}",
                              split="holdout" if side else "train", before=a+".png", after=b+".png",
                              sequence="restart" if side else "sweep", frame=frame,
                              masks=[a+"-mask.png", b+"-mask.png"], ids=b+"-ids.png",
                              depth=[a+"-depth.png", b+"-depth.png"], depth_scale=.001,
                              normals=[a+"-normal.png", b+"-normal.png"],
                              features=guides(side, -42+21*tick),
                              anchors=dict(tip=[ref, ref, measured]), regions=dict(needle=[120, 44, 144, 116])))
    data = dict(schema="greenware.capture/1", asset="dial", scene="inspection", fps=60,
                labels={"1": "dial face", "2": "needle", "3": "hub", "4": "stripe"}, views=views,
                metadata={"synthetic": True, "depth_unit": "metres"})
    path = root/"captures.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf8")
    print(qa_run(manifest=path, out=root/"inspection").text())


if __name__ == "__main__":
    main()
