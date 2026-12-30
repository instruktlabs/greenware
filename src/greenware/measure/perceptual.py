"""Optional perceptual rendering differences and synchronized local QA recordings."""
from pathlib import Path

import numpy as np
from PIL import Image

from .landmarks import _positive


def flip_error(before, after, *, ppd):
    """Return the LDR-FLIP map at a specified number of display pixels per degree.

    Supply matched uint8 sRGB images. There is no rescaling or geometric alignment.
    """
    a, b = np.asarray(before), np.asarray(after)
    if (a.shape != b.shape or a.ndim != 3 or not a.size or a.shape[2] != 3 or
            a.dtype != np.uint8 or b.dtype != np.uint8 or not _positive(ppd) or not 1 <= ppd <= 250):
        raise ValueError("LDR-FLIP requires matching RGB uint8 renders and 1 to 250 pixels per degree")
    try:
        import flip_evaluator
    except ImportError as exc:
        raise ValueError("Install flip-evaluator for FLIP maps or remove flip_ppd") from exc
    result, _, _ = flip_evaluator.evaluate(a.astype(np.float32)/255, b.astype(np.float32)/255, "LDR",
                                            inputsRGB=True, applyMagma=False, computeMeanError=False,
                                            parameters={"ppd": float(ppd)})
    if result.shape != (*a.shape[:2], 1) or not np.isfinite(result).all():
        raise ValueError("FLIP evaluator did not produce a finite scalar error map")
    return result[:, :, 0]


def record_inspection(report, folder):
    """Log the staged review images, errors and optional 3D anchors to a local RRD."""
    try:
        import rerun as rr
    except ImportError as exc:
        raise ValueError("Install rerun-sdk to record an RRD or disable recording") from exc
    stream = rr.RecordingStream("greenware-capture")
    path = Path(folder)/"inspection.rrd"
    if path.exists():
        raise ValueError("Use a fresh inspection directory")
    try:
        stream.save(path)
        stream.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        for index, row in enumerate(report["views"].values()):
            view = row["capture"]
            stream.set_time("capture", sequence=index)
            stream.log("view", rr.TextDocument(" / ".join(view[k] for k in
                       ("name", "split", "camera", "light", "pose"))))
            files = ("before", "after", "heat", "owners", "normals", "depth", "flip", "anchors")
            for name in files:
                file = Path(folder)/row["folder"]/(name+".png")
                if file.exists():
                    with Image.open(file) as im:
                        stream.log("images/"+name, rr.Image(np.asarray(im.convert("RGB"))))
                else:
                    stream.log("images/"+name, rr.Clear.flat())
            stream.log("metrics/changed_pixels", rr.Scalars(row["changed_px"]))
            points = view.get("world_points")
            if points:
                stream.log("world/anchors", rr.Points3D(list(points.values()), labels=list(points)))
            else:
                stream.log("world/anchors", rr.Clear.flat())
        stream.flush()
    finally:
        stream.disconnect()
    return path.name
