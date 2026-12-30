"""Compare a textured panel in motion, with two stable marks and one bad sample."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from greenware import qa_run


def frames():
    seed = np.random.default_rng(7)
    grain = cv2.GaussianBlur(seed.integers(20, 174, (170, 240), dtype=np.uint8), (5, 5), .85)
    paint = np.repeat(grain[..., None], 3, axis=2)
    paint[75, 51] = 235
    paint[87, 134:148] = 240
    for step in (-1, 0, 1):
        clean = np.roll(paint, (2*step, 4*step), (0, 1))
        candidate = clean.copy()
        if step == 0:
            candidate[105, 117] = 237
            candidate[113, 188:198] = 223
        yield clean, candidate


def example(root):
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (a, b) in enumerate(frames()):
        name = f"panel-{i}"
        view = dict(name=name, camera="front", pose="sliding", light="diffuse", split="train",
                    frame=i, sequence="slide", before=name+"-a.png", after=name+"-b.png")
        rows.append(view)
        for key, image in (("before", a), ("after", b)):
            Image.fromarray(image).save(root/view[key])
    manifest = root/"captures.json"
    doc = dict(schema="greenware.capture/1", asset="panel", scene="calibration", fps=60, views=rows)
    manifest.write_text(json.dumps(doc, indent=2), encoding="utf8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(qa_run(manifest=example(args.out), out=args.out/"review", sparkles=40).text())
