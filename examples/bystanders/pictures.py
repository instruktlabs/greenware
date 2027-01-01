"""Turn a sheet of generated faces or clothes into pictures that every person in the crowd can wear.

    python pictures.py check faces.png --kind faces --grid 4 4
    python pictures.py mark  faces.png --kind faces --grid 4 4 --out marks/
    python pictures.py fit   faces.png --kind faces --marks marks/marks.json --source source.json --out OUT/

`check` names the tiles to make again. `mark` draws rulers on every tile, for you to read where the eyes or the hem
are. `fit` moves those places to where the model has them, and writes the picture and its record. No step uses a
network or an image tool: any tool, or a person, may have made the sheet. docs/generated-crowd-pictures.md explains it.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Where the model has each mark, as shares of a fitted tile from its top left corner.
FACE = {"left_eye": (.363, .42), "right_eye": (.637, .42), "nose": (.5, .605), "mouth": (.5, .729), "chin": (.5, .925)}
SHAPES = "jacket", "hoodie", "shirt", "blazer", "jumper", "cardigan", "dungarees", "dress"
TOP, TALL = 1.47, .70  # a garment tile runs from this height on a standing person down this far, in metres
HEMS = {"jacket": .88, "hoodie": .885, "shirt": .905, "blazer": .79, "jumper": .90, "cardigan": .82}
WAISTS = {"dungarees": 1.05, "dress": 1.047}
MARKS = {"faces": tuple(FACE), "garments": ("neck", "left", "right", "waist", "hem")}
SOURCE = {"made_with": "the tool and its version", "prompt": "the words you gave it", "date": "the day",
          "rights": "why you may use the picture in this project", "shows": "for faces, that these are invented adults"}


def linear(v):
    v = np.asarray(v, float) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def cut(path, grid):
    picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if picture is None:
        raise SystemExit(f"{path} is not a picture that opens: save the sheet as a PNG and give its path")
    columns, rows = grid
    high, wide = picture.shape[0] / rows, picture.shape[1] / columns
    return [picture[round(r * high):round((r + 1) * high), round(c * wide):round((c + 1) * wide)]
            for r in range(rows) for c in range(columns)]


def subject(tile):
    """Which pixels belong to the subject: those unlike the plain background along the tile's upper edges."""
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(float)
    high, wide = tile.shape[:2]
    edge = max(2, wide // 60)
    rim = np.vstack([lab[:edge].reshape(-1, 3), lab[:high // 3, :edge].reshape(-1, 3), lab[:high // 3, -edge:].reshape(-1, 3)])
    plain = np.median(rim, 0)
    noise = np.percentile(np.linalg.norm(rim - plain, axis=1), 60)
    mask = (np.linalg.norm(lab - plain, axis=2) > max(14, noise * 4)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool), noise


def head(tile):
    """The whole head, without gaps where skin or a grey beard is as grey as the background."""
    mask = subject(tile)[0].astype(np.uint8)
    count, parts, about, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        mask = parts == 1 + np.argmax(about[1:, cv2.CC_STAT_AREA])
    return (np.maximum.accumulate(mask, 1) & np.maximum.accumulate(mask[:, ::-1], 1)[:, ::-1]).astype(bool)


def hair_tone(tile, tone, middle, apart):
    """The usual colour above the brows that is neither skin nor background. A bald head gives its own skin."""
    x, y, r = middle[0], middle[1], apart
    part = np.s_[:max(1, int(y - r * .6)), max(0, int(x - r * .8)):int(x + r * .8)]
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(float)
    skin = cv2.cvtColor(np.uint8([[np.clip(tone, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    shown = cv2.erode(subject(tile)[0].astype(np.uint8), np.ones((5, 5), np.uint8))[part] > 0
    # Hue tells white hair from light skin, and lightness tells dark hair from dark skin. Shaded skin is neither.
    unlike = np.linalg.norm((lab[part] - skin) * (.35, 1.6, 1.6), axis=2)[shown]
    if (unlike > 18).sum() <= len(unlike) * .08:
        return tone
    return np.median(tile[part][shown][unlike >= max(18, np.percentile(unlike, 60))], 0)


def carry(colours, weight, reach):
    """Colours smoothed where `weight` has them, and carried on from there, from near places first."""
    total, known = np.zeros_like(colours), np.zeros(weight.shape)
    for step in range(5):
        near = cv2.GaussianBlur(weight, (0, 0), reach * 2 ** step)
        here = np.clip(near * 4, 0, 1) * (1 - known)
        total += cv2.GaussianBlur(colours * weight[..., None], (0, 0), reach * 2 ** step) / np.maximum(near, 1e-6)[..., None] * here[..., None]
        known += here
    return (total + 1e-6 * colours) / (known + 1e-6)[..., None]


def check(tiles, kind):
    """What is wrong with each tile, in words that say how to ask for a better one."""
    found, sizes = [], []
    for n, tile in enumerate(tiles):
        mask, noise = subject(tile)
        high, wide = mask.shape
        said = []
        if noise > 7:
            said.append("the background is not plain: ask for one flat colour with no shadow")
        if mask.mean() < .12:
            found.append((n, [*said, "almost nothing stands out from the background: ask for a plainer one"]))
            continue
        across = np.flatnonzero(mask[: int(high * (.8 if kind == "faces" else 1))].any(0))
        if mask[:max(1, round(high * .004))].any():
            said.append("the top is cut off: ask for space above it")
        if kind == "faces" and (mask[: int(high * .8), 0].any() or mask[: int(high * .8), -1].any()):
            said.append("it touches a side of its tile: ask for space on both sides")
        sizes.append((n, (across[-1] - across[0]) / wide))
        if kind == "faces":
            light = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(float)
            half = [np.median(side[m]) for side, m in ((light[:, :wide // 2], mask[:, :wide // 2]),
                                                       (light[:, wide // 2:], mask[:, wide // 2:]))]
            if max(half) > min(half) * 1.35:
                said.append("one side is much lighter: ask for soft, even light from the front")
        else:
            colour = tile[cv2.erode(mask.astype(np.uint8), np.ones((9, 9))) > 0].astype(float)
            strength = (colour.max(1) - colour.min(1)) / np.maximum(colour.max(1), 1)
            if np.median(strength) > .16:
                said.append("the cloth has a colour: ask for neutral grey, so that the game can tint it")
            if np.median(colour) < 60 or np.median(colour) > 205:
                said.append("the cloth is too dark or too light to tint: ask for middle grey")
        if said:
            found.append((n, said))
    if sizes and kind == "faces":
        usual = np.median([s for _, s in sizes])
        found += [(n, [f"the head is {s / usual:.0%} of the usual width: ask for one size in every tile"])
                  for n, s in sizes if not .8 < s / usual < 1.25]
    return sorted(found)


def rulers(tiles, grid, kind, out):
    """Pages of tiles with rulers from 0 to 100, and a file of marks to fill in."""
    out.mkdir(parents=True, exist_ok=True)
    side, pages = 480, []
    for start in range(0, len(tiles), 4):
        page = []
        for n in range(start, start + 4):
            if n >= len(tiles):
                page.append(np.zeros((side, side, 3), np.uint8))
                continue
            tile = cv2.resize(tiles[n], (side, side), interpolation=cv2.INTER_CUBIC)
            for k in range(5, 100, 5):
                at, strong = round(side * k / 100), k % 10 == 0
                for a, b in (((at, 0), (at, side)), ((0, at), (side, at))):
                    line = tile.copy()
                    cv2.line(line, a, b, (255, 255, 0) if strong else (0, 0, 0), 1)
                    tile = cv2.addWeighted(line, .55 if strong else .25, tile, .45 if strong else .75, 0)
                if strong:
                    for place in ((at + 2, 11), (2, at - 3)):
                        cv2.putText(tile, str(k), place, cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(tile, str(k), place, cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"tile {n}", (side - 90, side - 10), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(tile, f"tile {n}", (side - 90, side - 10), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            page.append(cv2.copyMakeBorder(tile, 0, 4, 0, 4, cv2.BORDER_CONSTANT))
        page = [cv2.resize(p, (side, side)) if p.shape[0] != side else p for p in page]
        name = out / f"page-{start // 4}.png"
        cv2.imwrite(str(name), np.vstack([np.hstack(page[:2]), np.hstack(page[2:])]))
        pages.append(name)
    marks = out / "marks.json"
    if not marks.exists():  # never write over marks that somebody read
        blank = {"faces": {m: [None, None] for m in MARKS["faces"]}, "garments": {m: None for m in MARKS["garments"]}}[kind]
        rows = [dict(blank) if kind == "faces" else {"shape": SHAPES[n % len(SHAPES)], **blank} for n in range(len(tiles))]
        marks.write_text("{\n \"kind\": %s,\n \"grid\": %s,\n \"tiles\": [\n  %s\n ]\n}\n" % (
            json.dumps(kind), json.dumps(grid), ",\n  ".join(map(json.dumps, rows))), encoding="utf-8")
    return pages, marks


def number(row, name, n, need=2):
    v = row.get(name)
    v = v if isinstance(v, list) else [v]
    if len(v) != need or not all(isinstance(x, (int, float)) and 0 <= x <= 100 for x in v):
        raise SystemExit(f"tile {n} has no {name}: read it from the ruler page, from 0 to 100, and write it in the marks")
    return np.array(v, float) / 100


def spread(x, known, given):
    """Straight lines through the known places, carried on past the first and the last."""
    out = np.interp(x, known, given)
    for end, inner, past in ((0, 1, x < known[0]), (-1, -2, x > known[-1])):
        out[past] = given[end] + (x[past] - known[end]) * (given[end] - given[inner]) / (known[end] - known[inner])
    return out


def soft(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def face(tile, row, n, side):
    p = {name: number(row, name, n) * tile.shape[1::-1] for name in FACE}
    eyes, middle = p["right_eye"] - p["left_eye"], (p["right_eye"] + p["left_eye"]) / 2
    apart = np.linalg.norm(eyes)
    tilt = np.degrees(np.arctan2(eyes[1], eyes[0]))
    if eyes[0] <= 0:
        raise SystemExit(f"tile {n}: left_eye is the one on the left of the picture. Swap the two in the marks")
    if abs(tilt) > 8:
        raise SystemExit(f"tile {n} leans by {tilt:.0f} degrees: make it again, facing the camera with a level head")
    across, down = eyes / apart, np.array([-eyes[1], eyes[0]]) / apart
    order = ("nose", "mouth", "chin")
    along = [0.] + [float((p[m] - middle) @ down) for m in order]
    if np.any(np.diff(along) < apart * .12):
        raise SystemExit(f"tile {n}: nose, mouth and chin must follow each other down from the eyes. Read its page again")
    if abs((p["nose"] - middle) @ across) > apart * .2:
        raise SystemExit(f"tile {n} looks to one side: make it again, facing the camera")
    v, u = np.mgrid[0:side, 0:side].astype(float)
    u, v = (u + .5) / side, (v + .5) / side
    rows = [FACE["left_eye"][1]] + [FACE[m][1] for m in order]
    aside = [0.] + [float((p[m] - middle) @ across) for m in order[:2]] + [float((p["chin"] - middle) @ across)]
    y = spread(v.ravel(), rows, along).reshape(v.shape)
    x = (u - .5) * apart / (FACE["right_eye"][0] - FACE["left_eye"][0]) + np.interp(v, rows, aside)
    where = middle[:, None, None] + across[:, None, None] * x + down[:, None, None] * y
    out = cv2.remap(tile, where[0].astype(np.float32), where[1].astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    mask = head(tile)
    # The part to keep is the middle of the face: no ears, no hair, and not the sides, where the light falls away.
    away = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] / apart
    away = cv2.remap(away.astype(np.float32), where[0].astype(np.float32), where[1].astype(np.float32), cv2.INTER_LINEAR)
    oval = np.hypot((u - .5) / np.interp(v, (.42, .73, .93), (.30, .25, .17)), np.where(v < .56, (v - .56) / .42, (v - .56) / .36))
    keep = (1 - soft(oval, .8, 1.)) * soft(away, .08, .26)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(float)
    cheeks = np.vstack([lab[int(side * .5):int(side * .62), int(side * c):int(side * d)].reshape(-1, 3) for c, d in ((.28, .4), (.6, .72))])
    unlike = np.linalg.norm((lab - np.median(cheeks, 0)) * (.6, 1, 1), axis=2)
    # Hair over the forehead goes too, with a little room around it. Brows start lower down.
    stray = cv2.dilate(cv2.GaussianBlur(unlike, (0, 0), side / 170), np.ones((side // 18, side // 18), np.uint8))
    keep *= 1 - soft(stray, 14, 24) * (1 - soft(v, .22, .27))
    # One tone for the whole head, the neck and the hands: the usual one of the skin that is kept.
    bare = keep * (1 - soft(unlike, 16, 34))
    tone = np.array([np.median(out[..., k][bare > .6]) for k in range(3)])
    hair = hair_tone(tile, tone, middle, apart)
    # Take out the slow change of the studio's light, which would end as a dark rim. Beard, brows and lips do not count
    # as light: there the change comes from the skin around them.
    slow = carry(out / tone, bare, side * .05)
    even = out / np.clip(slow, .55, 1.6) ** .85
    # Outside that part, carry the colours at its edge outwards and let them settle into the tone. Nothing ends in a line.
    wide = carry(even, keep, side * .02)
    settle = np.clip(cv2.GaussianBlur((keep > .5).astype(np.float32), (0, 0), side * .045) * 2, 0, 1)[..., None]
    mixed = even * keep[..., None] + (wide * settle + tone * (1 - settle)) * (1 - keep[..., None])
    show = soft(settle[..., 0], .0, .25)
    mixed = mixed * show[..., None] + tone * (1 - show[..., None])
    return np.dstack([mixed, show * 255]), {"skin": linear(tone[::-1]).round(4).tolist(), "hair": linear(hair[::-1]).round(4).tolist()}


def garment(tile, row, n, size):
    shape = row.get("shape")
    if shape not in SHAPES:
        raise SystemExit(f"tile {n}: shape must be one of {', '.join(SHAPES)}")
    high, wide = tile.shape[:2]
    left, right, neck = (float(number(row, m, n, 1)[0]) for m in ("left", "right", "neck"))
    if right - left < .15:
        raise SystemExit(f"tile {n}: left and right are the sides of the body at the chest. Read its page again")
    known, given = [0.], [neck * high]
    for name, places in (("waist", WAISTS), ("hem", HEMS)):
        if shape in places:
            known.append((TOP - places[shape]) / TALL)
            given.append(float(number(row, name, n, 1)[0]) * high)
    if np.any(np.diff(given) <= 0):
        raise SystemExit(f"tile {n}: neck, waist and hem must follow each other downwards. Read its page again")
    v, u = np.mgrid[0:size[1], 0:size[0]].astype(float)
    u, v = (u + .5) / size[0], (v + .5) / size[1]
    y = spread(v.ravel(), known, given).reshape(v.shape)
    x = (left + (right - left) * (.02 + u * .96)) * wide
    mask, _ = subject(tile)
    inside = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    light = linear(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    usual = float(np.median(light[inside > 0]))
    where = x.astype(np.float32), y.astype(np.float32)
    # Take out most of the slow change from light to dark: the game's own light makes that. Folds and seams stay.
    slow = cv2.GaussianBlur(light * inside, (0, 0), wide * .1) / np.maximum(cv2.GaussianBlur(inside, (0, 0), wide * .1), .05)
    light = light / np.maximum(slow / usual, .2) ** .75
    detail = cv2.remap(light, *where, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / usual
    show = cv2.remap(inside, *where, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Fade out where the picture ends, so that a cropped skirt has no line across it.
    show = show * soft(high * .995 - y, 0, high * .05)
    grey = np.clip(detail / 2, .12, .95) * show + .5 * (1 - show)  # half grey leaves a tint as it is
    return np.dstack([np.repeat(grey[..., None] * 255, 3, 2), show * 255]), {"shape": shape}


def fit(path, marks, source, out, groups, quality):
    kind, grid = marks["kind"], marks["grid"]
    missing = [f"{k} ({v})" for k, v in SOURCE.items() if not str(source.get(k, "")).strip() and (k != "shows" or kind == "faces")]
    if missing:
        raise SystemExit("the source record needs " + ", ".join(missing))
    tiles = cut(path, grid)
    if len(marks["tiles"]) != len(tiles):
        raise SystemExit(f"the marks have {len(marks['tiles'])} tiles and the sheet has {len(tiles)}")
    size = (256, 256) if kind == "faces" else (256, 512)
    made = [face(t, m, n, size[0]) if kind == "faces" else garment(t, m, n, size) for n, (t, m) in enumerate(zip(tiles, marks["tiles"]))]
    if kind == "garments":  # place.py looks a garment up by its shape, in the order of SHAPES
        order = [next((k for k, (_, about) in enumerate(made) if about["shape"] == s), None) for s in SHAPES]
        lost = [s for s, k in zip(SHAPES, order) if k is None]
        if lost:
            raise SystemExit(f"the sheet has no {', '.join(lost)}: every shape of clothing needs a tile")
        made, grid = [made[k] for k in order], [4, 2]
    columns, rows = grid
    sheet = np.vstack([np.hstack([made[r * columns + c][0] for c in range(columns)]) for r in range(rows)])
    out.mkdir(parents=True, exist_ok=True)
    name = f"{kind}.webp"
    pixels = np.clip(np.rint(sheet), 0, 255).astype(np.uint8)[..., [2, 1, 0, 3]]
    # `exact` keeps the colour where nothing shows, which smaller copies of the picture mix in.
    Image.fromarray(pixels).save(out / name, "WEBP", quality=quality, method=6, exact=True)
    record = {"schema": 1, "kind": kind, "picture": name, "columns": columns, "rows": rows,
              "tiles": [about for _, about in made], "source": {k: source[k] for k in SOURCE if source.get(k)}}
    if kind == "faces":
        record["groups"] = groups or {"broad": list(range(len(made))), "slim": list(range(len(made)))}
    (out / f"{kind}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return out / name, (out / name).stat().st_size


def group(text):
    name, _, places = text.partition("=")
    low, _, high = places.partition("-")
    if name not in ("broad", "slim") or not low.isdigit() or not (high or low).isdigit():
        raise argparse.ArgumentTypeError("write a build and its tiles, such as broad=0-7")
    return name, list(range(int(low), int(high or low) + 1))


def main(given=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("check", "mark", "fit"))
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--kind", choices=tuple(MARKS))
    parser.add_argument("--grid", type=int, nargs=2, metavar=("COLUMNS", "ROWS"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--marks", type=Path)
    parser.add_argument("--source", type=Path, help="a JSON file: " + ", ".join(SOURCE))
    parser.add_argument("--groups", type=group, nargs="*", help="which faces suit which build: broad=0-7 slim=8-15")
    parser.add_argument("--quality", type=int, default=82)
    a = parser.parse_args(given)
    if a.step == "fit":
        if not (a.marks and a.source and a.out):
            parser.error("fit needs --marks, --source and --out")
        marks, source = (json.loads(f.read_text(encoding="utf-8")) for f in (a.marks, a.source))
        made, size = fit(a.sheet, marks, source, a.out, dict(a.groups or ()), a.quality)
        print(f"{made}: {size:,} bytes. Look at it, then at the crowd up close.")
        return 0
    if not (a.kind and a.grid):
        parser.error(f"{a.step} needs --kind and --grid")
    tiles = cut(a.sheet, a.grid)
    if a.step == "mark":
        if not a.out:
            parser.error("mark needs --out")
        pages, marks = rulers(tiles, a.grid, a.kind, a.out)
        print("\n".join(map(str, pages)), f"\nRead {', '.join(MARKS[a.kind])} from the pages and write them in {marks}")
        return 0
    found = check(tiles, a.kind)
    for n, said in found:
        print(f"tile {n} (row {n // a.grid[0] + 1}, column {n % a.grid[0] + 1}): {'; '.join(said)}")
    print(f"{len({n for n, _ in found})} of {len(tiles)} tiles to make again" if found else f"all {len(tiles)} tiles look usable")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
