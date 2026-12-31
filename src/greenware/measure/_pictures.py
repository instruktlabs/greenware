"""What the picture measurements share: OpenCV, loaded when first used, and saved pictures read with plain refusals.

OpenCV compares finished pictures. No build, level or sheet uses it, so nothing here may be imported by the author
modules a program loads, and `cv2` is imported only inside `opencv()`.
"""
from __future__ import annotations

from numbers import Real
import os
from pathlib import Path

import numpy as np

from greenware.errors import Fault

FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "TIFF")
PICTURE_PIXELS = 16_777_216  # 4096 x 4096. OpenCV's own remap and tracking stop at 32,767 on a side.


def opencv():
    """The cv2 module, or a refusal that says the installation is at fault. OpenCV comes with Greenware."""
    try:
        import cv2
    except ImportError as exc:
        raise Fault(f"OpenCV, which compares pictures, cannot be loaded ({exc})",
                    "run greenware doctor, which names the packages to repair") from None
    if not hasattr(cv2, "connectedComponentsWithStats"):  # what is left when one of two OpenCV packages is removed
        raise Fault("OpenCV is only partly installed: the cv2 module has none of its functions",
                    "run greenware doctor, which names the packages to repair")
    return cv2


def named(path) -> str:
    """A path as a refusal shows it: from the working folder, or a file elsewhere by its own name and its folder's."""
    full = Path(os.path.abspath(Path(path).expanduser()))
    here = Path.cwd()
    return full.relative_to(here).as_posix() if full.is_relative_to(here) else "/".join(full.parts[-2:])


def picture_size(path) -> tuple[int, int]:
    """The width and height of a picture file, read from its header. Refuses what cannot be compared."""
    from PIL import Image

    file, name = Path(path).expanduser(), named(path)
    if file.is_dir():
        raise Fault(f"{name} is a folder, not a picture", "give the picture file inside it")
    if not file.is_file():
        raise Fault(f"there is no picture at {name}", "check the path. Paths start at the folder you work in")
    too_large = Fault(f"{name} is too large to compare: a picture has at most {PICTURE_PIXELS:,} pixels, "
                      "and at most 32,766 on a side", "draw it smaller, or cut the same region from both pictures")
    try:
        with Image.open(file, formats=FORMATS) as image:
            width, height, mode, frames = *image.size, image.mode, getattr(image, "n_frames", 1)
    except Image.DecompressionBombError:
        raise too_large from None
    except (OSError, SyntaxError, ValueError):
        raise Fault(f"{name} is not a picture that can be read here",
                    "give a PNG, JPEG, WebP, BMP or TIFF file. Save a video's frames as PNG pictures first") from None
    if width * height > PICTURE_PIXELS or max(width, height) > 32_766:
        raise too_large
    if mode.startswith(("I", "F")):
        raise Fault(f"{name} holds 16-bit or floating values, and pictures are compared as 8-bit display colour",
                    "save it as an 8-bit PNG, the same way on both sides")
    if frames > 1:
        raise Fault(f"{name} holds {frames} frames", "save the frame you want to compare as a picture of its own")
    return width, height


def read_picture(path):
    """A checked picture file as an RGBA Pillow image, fully decoded."""
    from PIL import Image

    picture_size(path)
    try:
        with Image.open(Path(path).expanduser(), formats=FORMATS) as image:
            return image.convert("RGBA")
    except (OSError, SyntaxError, ValueError):
        raise Fault(f"{named(path)} is damaged or cut short", "save or draw that picture again") from None


def strongest(cv, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The largest difference of any channel, for each pixel of two RGB pictures. NumPy's max over channels is far slower."""
    red, green, blue = cv.split(cv.absdiff(a, b))
    return cv.max(cv.max(red, green), blue)


def on_backdrop(image, colour) -> np.ndarray:
    """RGB bytes of a Pillow image laid over one solid colour, as a screen shows straight alpha."""
    from PIL import Image

    canvas = Image.new("RGBA", image.size, (*colour, 255))
    return np.asarray(Image.alpha_composite(canvas, image.convert("RGBA")).convert("RGB"))


# What the experimental fits share.

def positive(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and 0 < value < float("inf")


def real(data, name: str, columns: int | None = None) -> np.ndarray:
    """The data as floats; with `columns`, as rows of that many."""
    try:
        array = np.asarray(data)
    except ValueError:  # rows of different lengths
        array = np.empty(0, object)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise Fault(f"{name} holds something other than finite numbers", f"give {name} as plain numbers")
    if columns and (array.ndim != 2 or array.shape[1] != columns or not len(array)):
        raise Fault(f"{name} has the shape {array.shape}", f"give {name} as rows of {columns} numbers, one row a point")
    return array.astype(float)


def weights_for(confidence, one: np.ndarray, other: np.ndarray, least: int) -> np.ndarray:
    """How much each pair of points counts, once there are enough pairs."""
    if len(one) != len(other):
        raise Fault(f"{len(one)} points are paired with {len(other)}", "give both lists the same points in the same order")
    weights = np.ones(len(one)) if confidence is None else real(confidence, "confidence")
    if weights.shape != (len(one),) or weights.min() < 0:
        raise Fault("confidence does not give each point one weight of 0 or more", f"give {len(one)} numbers, one a point")
    if np.count_nonzero(weights) < least:
        raise Fault(f"{np.count_nonzero(weights)} points count, and the fit needs at least {least}",
                    "mark more points, or give more of them a confidence above 0")
    return weights
