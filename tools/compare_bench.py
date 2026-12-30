"""Run from a Greenware checkout to compare a finish edit and a dimension edit."""
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image

from greenware import build, compare_views, picture


def main():
    # Every run gets its own directory. Keep earlier reference images intact.
    Path("out").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="bench-study-", dir="out")).relative_to(Path.cwd())
    views = [dict(eye=eye, target=[0, 0, .46], ortho_height=2.14)
             for eye in [[0, -3, .46], [2, -2, 1.6]]]
    for name, params in [("original", {}), ("paint", dict(paint="#da4848")), ("wide", dict(width=1.86))]:
        out = root/name
        build(program="examples/trailstop/bench.gw.py", params=params, out=str(out), pictures=False)
        picture(bundle=str(out/"bench"), views=views, size=512, each=True, name="study")
    pairs = {}
    for name in ("paint", "wide"):
        for i in [1, 2]:
            original = root/f"original/bench/pictures/study.{i}.png"
            changed = root/f"{name}/bench/pictures/study.{i}.png"
            # Only the front projection has a uniform background. Include the
            # whole scene, including the cast shadow, for the oblique view.
            with Image.open(original) as im:
                options = (dict(background=list(im.convert("RGB").getpixel((0, 0))), tolerance=4)
                           if i == 1 else dict(frame=True))
            key = name + (" front" if i == 1 else " angled scene")
            pairs[key] = dict(before=str(original), after=str(changed), **options)
    print(compare_views(out=str(root/"comparison"), pairs=pairs).text())


if __name__ == "__main__":
    main()
