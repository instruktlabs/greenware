"""Twelve dressed adults. Change a row of LOOKS, or the cut of a garment below, and build again.

Every look has the same joints for its pose, so one motion fits them all. A seated person is DROP lower and rests both
hands on the lap.
"""
import numpy as np

from body import (BODY, BOTTOM, DETAIL, FEATURE, HAIR, HEAD, INNER, LEFT, RIGHT, SHOE, SKIN, TOP, TRIM, Mold, Surface,
                  around, ease, limb, row, split, trunk, unit)

DROP = .385
RIG = {"stand": {"neck": (0., .012, 1.5), "shoulder": (.162, 0., 1.375), "elbow": (.225, .012, 1.125),
                 "wrist": (.238, -.055, .872), "finger": (.238, -.083, .69)},
       "sit": {"neck": (0., .012, 1.115), "shoulder": (.162, 0., .99), "elbow": (.23, -.022, .742),
               "wrist": (.152, -.25, .643), "finger": (.112, -.425, .622)}}
EYES, PUPIL = 1.632, .0315  # height of the eyes and half the distance between them


def srgb(text):
    v = np.array([int(text[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


# name: build, garment, lower half, hair, pose, colours of top, inner, lower half, shoes, hair and skin
LOOKS = {
    "rain_jacket": ("broad", "jacket", "trousers", "short", "stand", "#b98a2f #e4e0d6 #3b4250 #5b4634 #2e2420 #c98f6d"),
    "hoodie": ("broad", "hoodie", "jeans", "curls", "stand", "#6d7f74 #d8d8d4 #46566e #d9d6cf #1d1715 #7b4b33"),
    "shirt": ("broad", "shirt", "trousers", "crop", "stand", "#8fa9c4 #e8e8e4 #6b5c49 #4a3426 #6b4a2c #dba684"),
    "blazer": ("broad", "blazer", "trousers", "bald", "stand", "#4a5361 #dfe2e4 #3c434f #2c2422 #2a2321 #5b3826"),
    "jumper": ("slim", "jumper", "skirt", "bob", "stand", "#a4553f #e8e0d2 #4c4a55 #3a2c28 #52301e #e2b294"),
    "cardigan": ("slim", "cardigan", "trousers", "bun", "stand", "#79657f #e9e4da #3f4a52 #6d5443 #251c1a #a86f4d"),
    "dungarees": ("slim", "dungarees", "jeans", "long", "stand", "#506a86 #dccfae #506a86 #b9b2a5 #1b1617 #c78d66"),
    "dress": ("slim", "dress", "dress", "bob", "stand", "#3f6f68 #e8e0d2 #3f6f68 #6a4632 #8b6a45 #6d422d"),
    "seated_shirt": ("broad", "shirt", "trousers", "short", "sit", "#c3a78f #e8e8e4 #45505f #4b382c #3a3230 #a56d4c"),
    "seated_hoodie": ("broad", "hoodie", "jeans", "crop", "sit", "#525a6e #d8d8d4 #3c4654 #cfcac0 #2a2120 #d6a07c"),
    "seated_jumper": ("slim", "jumper", "trousers", "long", "sit", "#8d8f5c #e8e0d2 #4a4350 #57443a #6e4023 #dfae90"),
    "seated_cardigan": ("slim", "cardigan", "jeans", "curls", "sit", "#96584f #e9e4da #46586b #40322c #1c1615 #6a402c"),
}
SLEEVES = {"shirt": .56, "dungarees": .34, "dress": .44}  # share of the arm that is covered; the rest reach the wrist
BELT = srgb("#3a2a22")
TAILS = {"blazer": .79, "cardigan": .82}  # how far down a longer garment hangs over the legs
LOOSE = {"jacket": .017, "hoodie": .014, "blazer": .009, "jumper": .013, "cardigan": .009, "shirt": .007,
         "dungarees": .005, "dress": .003}


def lift(value, by):
    return tuple(v + by for v in value) if isinstance(value, tuple) else value + by


# ---- the grid from hips to crown

def torso_rows(build, top, lower, seated):
    """Rows from the hips to the crown, lowest first."""
    slim = build == "slim"
    more = LOOSE[top]
    hip, waist, chest, across = (.170, .122, .138, .148) if slim else (.163, .139, .158, .168)
    deep, bust = (.112, .124) if slim else (.108, .118)
    down = -DROP if seated else 0.
    cloth = BOTTOM if lower in ("trousers", "jeans") else TOP
    rows = []
    if seated:
        rows += [row((.598, .47), hip + .012, -.066, .15, matter=cloth, name="lowest", square=2.4),
                 row((.608, .515), hip + .008, -.088, .144, matter=cloth, level=1)]
    elif lower in ("trousers", "jeans"):
        rows += [row(.85, hip + .004, -.104, .116, matter=cloth, name="lowest", square=2.3),
                 row(.872 if top not in ("dungarees", "shirt") else .895, hip, -.105, .122, matter=cloth, level=1)]
    else:
        length, flare = (.52, .045) if lower == "skirt" else (.50, .062)
        skirt = BOTTOM if lower == "skirt" else TOP
        rows += [row(length + .012, hip + flare - .02, -.12, .125, matter=skirt, name="lowest"),
                 row(length, hip + flare, -.142, .146, matter=skirt, new=True),
                 row(.70, hip + flare * .55, -.132, .142, matter=skirt, level=1),
                 row(.88, hip + .006, -.112, .13, matter=skirt)]
    hem = {"jacket": .88, "hoodie": .885, "blazer": .876, "jumper": .90, "cardigan": .88, "shirt": .905,
           "dungarees": .97, "dress": .97}[top]
    if seated:
        hem = max(hem, .93)
    y = down
    if top == "dress":
        rows += [row(1.03 + y, waist + .006, -.092, .094),
                 row(1.031 + y, waist + .011, -.097, .099, matter=TRIM, new=True, tint=BELT, level=1),
                 row(1.064 + y, waist + .011, -.097, .099, matter=TRIM, new=True, tint=BELT),
                 row(1.065 + y, waist + .006, -.092, .094, matter=TRIM, tint=BELT, level=1),
                 row(1.09 + y, waist + .006, -.093, .094, new=True)]
    elif top == "dungarees":
        rows += [row(hem + y, hip - .012, -.102, .112, matter=cloth, level=1),
                 row(1.06 + y, waist + .012, -.097, .1, matter=cloth),
                 row(1.12 + y, waist + .013, -.104, .1, matter=cloth)]
    else:
        edge = hip + more + (.004 if top != "jumper" else -.004)
        front, back = -.108 - more, .122 + more
        if seated:
            front, back = -.112 - more, .118 + more
        # Turn the hem under, so that it stands off what is below it.
        low = (hem + y + .078, hem + y) if seated else hem + y
        rows += [row(lift(low, .006), hip + .002, front + more, back - more, matter=cloth, level=1),
                 row(low, edge, front, back, new=True, name="hem"),
                 row(lift(low, .035), edge + .002, front - .002, back, level=1)]
        rows += [row(1.05 + y, waist + more + .012, -.097 - more, .1 + more, name="waist")]
    r = more
    arm = {"new": top == "dungarees", "matter": INNER if top == "dungarees" else TOP}
    rows += [row(1.17 + y, (waist + chest) / 2 + r * .8 - .006, -.108 - r, .108 + r, level=2 if top == "dungarees" else 1, **arm),
             row(1.225 + y, chest - .013 + r * .55, -bust - r + .002, .112 + r, level=0, matter=arm["matter"]),
             row(1.29 + y, chest - .004 + r * .5, -bust - r, .114 + r, name="armpit", square=2.4, matter=arm["matter"]),
             row(1.36 + y, across + r * .5, -deep - r * .8, .112 + r, square=2.3, level=1, matter=arm["matter"]),
             row(1.45 + y, across - .022 + r * .4, -.074 - r * .6, .088 + r * .8, side=-.021, name="shoulder",
                 square=2.1, matter=arm["matter"]),
             row((1.462 + y, 1.482 + y), .094, -.05, .078, side=-.018, matter=arm["matter"], name="yoke")]
    rows += collar(top, y) + head_rows(y)
    return rows


def collar(top, y):
    """The edge of the clothing at the neck. An open garment shows the one under it."""
    if top in ("jacket", "hoodie"):
        high = .045 if top == "jacket" else .012
        return [row((1.468 + y, 1.492 + y), .073, -.05, .073, level=1),
                row((1.468 + high + y, 1.494 + high + y), .07, -.054, .076, name="collar"),
                row((1.464 + high + y, 1.49 + high + y), .061, -.045, .067, level=1)]
    if top in ("blazer", "cardigan"):
        under = dict(matter=INNER)
        return [row((1.464 + y, 1.489 + y), .076, -.0495, .0735, name="collar"),
                row((1.466 + y, 1.491 + y), .069, -.048, .068, new=True, level=1, **under),
                row((1.462 + y, 1.487 + y), .062, -.043, .063, level=1, **under)]
    matter = dict(matter=INNER if top == "dungarees" else TOP)
    return [row((1.466 + y, 1.492 + y), .073, -.049, .071, name="collar", **matter),
            row((1.462 + y, 1.488 + y), .066, -.043, .065, level=1, **matter)]


def head_rows(y):
    head = dict(matter=SKIN, limb=HEAD)
    return [row((1.464 + y, 1.488 + y), .057, -.04, .06, new=True, follow=.15, **head),
            row((1.506 + y, 1.53 + y), .053, -.04, .062, follow=.5, level=1, **head),
            row((1.519 + y, 1.56 + y), .051, -.06, .066, follow=.85, name="throat", **head),
            row((1.5225 + y, 1.575 + y), .054, -.092, .074, follow=1., square=2.0, name="chin", **head),
            row((1.537 + y, 1.59 + y), .063, -.1, .082, follow=1., level=1, name="jaw", **head),
            row((1.562 + y, 1.605 + y), .069, -.099, .09, follow=1., level=0, name="mouth", **head),
            row((1.588 + y, 1.62 + y), .073, -.1, .096, follow=1., name="nose", **head),
            row((1.612 + y, 1.636 + y), .0752, -.0965, .1, follow=1., level=0, name="cheek", **head),
            row((EYES + y, 1.652 + y), .0757, -.0925, .102, follow=1., level=1, name="eyes", **head),
            row((1.652 + y, 1.67 + y), .0765, -.0965, .102, follow=1., name="brow", **head),
            row((1.69 + y, 1.702 + y), .0745, -.09, .096, follow=1., level=1, name="forehead", **head),
            row((1.727 + y, 1.728 + y), .061, -.066, .074, follow=1., name="top", **head),
            row(1.748 + y, .034, -.034, .042, follow=1., level=1, name="crown", **head)]


NOSE = {"nose": .021, "cheek": .013, "eyes": .003, "mouth": .004, "brow": .002}


def features(points, r, n, ears=True):
    """Push the nose and the ears out of the head's rows."""
    points = points.copy()
    points[0, 1] -= NOSE.get(r["name"], 0.) * (1. if n > 8 else .55)
    if ears and n >= 16 and r["name"] in ("nose", "cheek", "eyes"):
        out = {"nose": .008, "cheek": .013, "eyes": .012}[r["name"]]
        for k, side in ((n // 4 + 1, 1), (3 * n // 4 - 1, -1)):
            points[k] += (side * out, .004, 0)
    return points


# ---- arms, legs and shoes

def arm(surface, start, side, look, detail, seated, skin, inner):
    build, top = look[:2]
    slim = .9 if build == "slim" else 1.
    loose = LOOSE[top] * .75
    shoulder, elbow, wrist, tip = (np.array(RIG["sit" if seated else "stand"][k])
                                   for k in ("shoulder", "elbow", "wrist", "finger"))
    covered = SLEEVES.get(top, 1.)
    cloth = INNER if top == "dungarees" else TOP
    upper, fore = elbow - shoulder, wrist - elbow
    out = np.array((1., 0, 0))
    # Which way the thumb side points along the arm: ahead, or for a hand on the lap, up and then inwards.
    marks = (0, .5, .7, .86, .975)
    thumbs = ((0, -1, 0), (0, -1, 0), (-.3, -.35, .9), (-.75, 0, .65), (-1, 0, .15)) if seated else ((0, -1, 0),) * 5
    # share along the arm (0 shoulder, .5 elbow, 1 wrist), half sizes, turn of the shoulder and elbow, finest level
    plan = [(.02, .052, .058, .12, 0), (.06, .049, .056, .32, 2), (.21, .034, .053, .85, 2), (.32, .040, .048, 1., 1), (.42, .0415, .045, 1.1, 0),
            (.50, .0405, .044, 1.5, 2), (.58, .041, .043, 1.9, 0), (.70, .038, .041, 2., 1), (.86, .03, .033, 2., 0),
            (.975, .0245, .028, 2., 2)]
    if covered < 1:
        plan = sorted(plan + [(covered, *np.array([np.interp(covered, [p[0] for p in plan], [p[k] for p in plan])
                                                   for k in (1, 2, 3)]), 2)])
    stations = []
    for share, across, deep, follow, level in plan:
        if share < .5:
            at, way = shoulder + upper * share * 2, upper / np.linalg.norm(upper)
            if share < .1:  # leave the armhole sideways, then turn down
                early = share < .05
                at = at + ((.008, 0, .001) if early else (.020 + loose * .8, 0, -.004))
                way = way * (.5 if early else .8) + out * (1.2 if early else 1.1)
            else:  # clear of the ribs
                at = at + (np.interp(share, (.21, .32, .42, .5), (.026, .014, .004, 0)), 0, 0)
        else:
            at, way = elbow + fore * (share - .5) * 2, fore / np.linalg.norm(fore)
            if share == .5:
                way = way + upper / np.linalg.norm(upper)
        dressed = share <= covered + 1e-9
        gain = loose if dressed else 0.
        s = dict(at=at, way=way, r=((deep + gain) * slim, (across + gain) * slim), follow=follow, level=level,
                 matter=cloth if dressed else SKIN, tint=(inner if cloth == INNER else (1., 1., 1.)) if dressed else skin)
        s["toward"] = np.array([np.interp(share, marks, [t[k] for t in thumbs]) for k in range(3)])
        s["edge"] = abs(share - (covered if covered < 1 else .975)) < 1e-9
        stations.append(s)
    # The cuff turns in, and the bare arm starts again inside it.
    done = []
    for s in stations:
        done.append(s)
        if s["edge"]:
            s["level"] = 2
            small = tuple(v - (loose + .004) * slim for v in s["r"])
            back = np.asarray(s["at"]) - fore / np.linalg.norm(fore) * .004
            done.append({**s, "at": back, "r": small, "level": 1, "edge": False})
            done.append({**s, "at": back, "r": small, "matter": SKIN, "tint": skin, "restart": True, "level": 2})
    hand, way = tip - wrist, (tip - wrist) / np.linalg.norm(tip - wrist)
    for share, deep, across, level in ((.16, .031, .0165, 1), (.38, .041, .0165, 2), (.58, .04, .0145, 1),
                                       (.82, .034, .0115, 0), (.985, .02, .0075, 2)):
        done.append(dict(at=wrist + hand * share, way=way, r=(deep * slim, across * slim), follow=2., level=level,
                         matter=SKIN, tint=skin, toward=thumbs[-1]))
    for s in done:
        for key in ("at", "way", "toward"):
            s[key] = np.asarray(s[key]) * (side, 1, 1)
    limb(surface, start, done, (0, -1, 0), LEFT if side > 0 else RIGHT, detail["level"], .006)
    if detail["level"] == 0:
        thumb(surface, side, wrist, hand, unit(thumbs[-1]), skin, slim)


def thumb(surface, side, wrist, hand, toward, skin, slim):
    piece, ahead = Surface(), unit(hand)
    way, base = toward * .52 + ahead * .85, wrist + hand * .3 + toward * .026 * slim
    across = np.cross(way, toward)
    label = LEFT if side > 0 else RIGHT
    ring = base + .012 * np.array([across, np.cross(way, across), -across, -np.cross(way, across)])[::side]
    last = piece.add(ring * (side, 1, 1), SKIN, label, 2., tint=skin)
    limb(piece, last, [dict(at=(base + way * t) * (side, 1, 1), way=way * (side, 1, 1), r=(r, r * .85), matter=SKIN,
                            tint=skin, follow=2.) for t, r in ((.025, .011), (.052, .0085))],
         toward * (side, 1, 1), label, 0, .006)
    surface.extras.append(piece)


def legs(surface, lowest, look, detail, seated, skin):
    build, _, lower = look[:3]
    slim = .93 if build == "slim" else 1.
    level = detail["level"]
    covered = lower in ("trousers", "jeans")
    matter, tint = (BOTTOM, (1., 1., 1.)) if covered else (SKIN, skin)
    if covered:
        starts = split(surface, lowest, (.03, .505) if seated else (.008, .79), 0)
    wide = .058 if lower == "trousers" else .052
    for side in (1, -1):
        if seated:
            path = [((.092, -.09, .528), (0, -.92, -.1), .083, .072, 1), ((.098, -.2, .53), (0, -1, 0), .077, .069, 2),
                    ((.105, -.33, .527), (0, -1, -.04), .066, .063, 0), ((.109, -.425, .512), (0, -.75, -.66), .06, .064, 2),
                    ((.11, -.455, .45), (0, -.12, -1), .056, .063, 1), ((.111, -.445, .33), (0, .05, -1), .055, .062, 0),
                    ((.112, -.435, .10), (0, .05, -1), wide, wide + .008, 2)]
        else:
            path = [((.09, .004, .765), (.02, 0, -1), .083, .094, 2), ((.093, .002, .64), (.02, 0, -1), .074, .081, 0),
                    ((.096, -.004, .48), (.01, .03, -1), .06, .066, 2), ((.098, .006, .36), (.01, .04, -1), .056, .065, 1),
                    ((.1, .012, .10), (0, .02, -1), wide, wide + .008, 2)]
        if not covered:  # bare legs come out of the skirt and go into the shoes
            path = [((.082, .004, .60), (.02, 0, -1), .062, .066, 2), ((.088, -.004, .48), (.01, .03, -1), .05, .054, 2),
                    ((.09, .012, .34), (.01, .04, -1), .05, .055, 1), ((.092, .02, .2), (0, .02, -1), .038, .042, 0),
                    ((.094, .02, .07), (0, .02, -1), .031, .036, 2)]
        stations = [dict(at=np.array(at) * (side, 1, 1), way=np.array(way) * (side, 1, 1), r=(a * slim, b * slim),
                         matter=matter, tint=tint, level=keep) for at, way, a, b, keep in path]
        if covered:
            hem = stations[-1]
            stations.append({**hem, "at": hem["at"] + (0, 0, .008), "r": tuple(v * .78 for v in hem["r"]), "level": 1})
            limb(surface, starts[0 if side > 0 else 1], stations, (1, 0, 0), BODY, level, 0.)
        else:
            piece = Surface()
            n = {0: 10, 1: 7, 2: 5}[level]
            turn = -2 * np.pi * np.arange(n) / n
            first = stations.pop(0)
            ring = piece.add(first["at"] + np.column_stack([np.cos(turn) * first["r"][0], np.sin(turn) * first["r"][1],
                                                            np.zeros(n)]), matter, tint=tint)
            piece.cap(ring[::-1])
            limb(piece, ring, stations, (1, 0, 0), BODY, level, 0.)
            surface.extras.append(piece)


def shoes(level, seated, slim, colour):
    piece = Surface()
    n = {0: 8, 1: 6, 2: 5}[level]
    turn = 2 * np.pi * (np.arange(n) + .5) / n
    for side in (1, -1):
        centre = (.112, -.437) if seated else (.1, .012)
        rings = []
        # Along the foot from heel to toe: distance ahead of the ankle, half width, height, finest level.
        for ahead, wide, high, keep in ((-.068, .024, .05, 1), (-.052, .037, .094, 2), (.02, .04, .1, 1),
                                        (.075, .045, .074, 0), (.135, .049, .053, 2), (.19, .036, .036, 1),
                                        (.208, .018, .02, 2)):
            if keep < level:
                continue
            x = np.cos(turn) * wide
            z = high / 2 + np.sign(np.sin(turn)) * np.abs(np.sin(turn)) ** .7 * high / 2
            out = side * (centre[0] + .02 * max(ahead, 0) / .2)
            ring = np.column_stack([out + x * (.93 if slim else 1.), np.full(n, centre[1] - ahead), np.maximum(z, 0.)])
            rings.append(piece.add(ring, SHOE, tint=colour))
        for a, b in zip(rings, rings[1:]):
            piece.bridge(a, b)
        piece.cap(rings[-1])
        piece.cap(rings[0][::-1])
    return piece


# ---- hair, face and trim

def skull(y, level=0):
    return Mold(head_rows(y)[3:], level, (0., .004, 1.755 + y))


def hair(style, level, y, colour, skin):
    if style == "bald":
        return []
    piece = Surface()
    n = DETAIL[level]["around"]
    turn = 2 * np.pi * np.arange(n) / n
    ahead = np.cos(turn)
    place, middle = skull(y).at, np.array((0., .006, 1.655 + y))
    thick = {"crop": .007, "short": .013, "curls": .03, "bob": .017, "bun": .009, "long": .015}[style]
    # Where the hair starts, in rows above the chin: nape, behind the ear, over it, temple, forehead.
    hangs = {"bob": 1.515, "long": 1.425}.get(style)
    line = np.interp(ahead, [-1, -.35, .1, .55, 1], [4.4, 4.4, 5.4, 7.15, 7.35] if hangs else [1.6, 2.2, 5., 7.15, 7.35])
    steps = {0: (0, .12, .35, .62, .86), 1: (0, .25, .72), 2: (0, .35, .75)}[level]
    top, last = 10., None
    label = dict(matter=HAIR, limb=HEAD, follow=1., tint=colour)

    # What hangs down starts from the ears back. In front it stays on the hairline.
    hang = ease(-ahead, -.42, .1)[:, None] * bool(hangs)

    # Some skin shows through along the hairline, so that it is not a hard line. Hanging hair stays full.
    thin = np.where(hang[:, 0] > 0, 0., (.35, .28, .2)[level])
    edge = {**label, "front": thin, "tint": colour + (skin - colour) * thin[:, None]}

    def grown(share):
        base = place(turn, line + (top - line) * share)
        by = thick * np.maximum(hang * .75, ease(share, -.05, .4)) + (.0025, .0075, .011)[level]
        if level == 0 and share == 0:  # close to the skin in front, so that no dark step shows there
            by = np.where(hang[:, 0] > 0, by[:, 0], .0012)[:, None]
        return base, base + (base - middle) / np.linalg.norm(base - middle, axis=1)[:, None] * by

    if hangs:
        start = grown(0)[1]
        # Up inside first, so that it is not empty from in front, then down and out.
        for share, wide in (((.1, .8), (.96, .8), (1., .95), (.5, 1.)) if level < 2 else ((1., 1.),)):
            low = np.column_stack([np.sin(turn) * .092 * wide, .010 - ahead * .108 * wide, np.full(n, hangs + y)])
            points = start + (low - start) * share * hang
            if wide == .8:
                points[:, :2] += (low - points)[:, :2] * hang * (1 - share)
            now = piece.add(points, **edge)
            if last is not None:
                piece.bridge(last, now)
            last = now
    for k, share in enumerate(steps):
        base, points = grown(share)
        if style == "curls":
            wave = np.sin(turn * 5 + k * 2.1) * np.sin(k * 1.7 + 1)
            points += (points - middle) * (.045 * wave * share ** .5)[:, None]
            points[:, 2] += .008 * share
        now = piece.add(points, HAIR, HEAD, 1., thin * (k == 0), colour + (skin - colour) * thin[:, None] * (k == 0))
        if last is None and level:
            inside = piece.add(base + (middle - base) * .14, **edge)
            piece.bridge(inside, now)
        elif last is not None:
            piece.bridge(last, now)
        last = now
    piece.cap(last, to=(0., .004, 1.755 + y + thick * .7 + (.0025, .0075, .011)[level]))
    pieces = [piece]
    if style == "bun" and level < 2:
        pieces.append(ball((0, .125, 1.69 + y), (.042, .036, .04), 8 if level == 0 else 5, 3, label))
    return pieces


def ball(at, size, n, rows, label):
    piece = Surface()
    turn = 2 * np.pi * np.arange(n) / n
    last = None
    for k in range(1, rows + 1):
        up = -np.cos(np.pi * k / (rows + 1))
        wide = np.sqrt(1 - up * up)
        now = piece.add(np.asarray(at) + np.column_stack([np.sin(turn) * wide, -np.cos(turn) * wide, np.full(n, up)])
                        * size, **label)
        if last is None:
            piece.cap(now[::-1], size[2] * (1 - abs(up)))
        else:
            piece.bridge(last, now)
        last = now
    piece.cap(last, size[2] * (1 - abs(up)))
    return piece


def face(level, y, skin, brown):
    """Painted eyes, brows and lips for people without a face picture. Drawn apart, so a game can leave them out."""
    if level == 2:
        return []
    piece, head = Surface(), skull(y)

    def patch(middle, size, n, colour, out, tilt=0.):
        turn = 2 * np.pi * np.arange(n) / n
        x = middle[0] + np.append(np.cos(turn) * size[0], 0)
        z = middle[1] + np.append(np.sin(turn) * size[1] + np.cos(turn) * tilt, 0)
        ids = piece.add(head.front(x, z + y, out), FEATURE, HEAD, 1., tint=colour)
        piece.faces += [(ids[i], ids[(i + 1) % n], ids[n]) for i in range(n)]

    for side in (1, -1):
        if level == 0:
            patch((side * PUPIL, EYES), (.0135, .0055), 8, srgb("#d9d2c8"), .003)
        patch((side * PUPIL, EYES), (.0062, .0056), 6, srgb("#2b1d16"), .0042)
        patch((side * .034, EYES + .021), (.016, .0028), 6, brown, .0035, .0012 * side)
    patch((0, EYES - .071), (.023, .0052), 8, skin * (.62, .40, .38), .0052)
    return [piece]


def strip(edges, matter, tint=(1., 1., 1.)):
    """A sheet through rows of places, facing out when each row runs towards the person's left as the rows go up."""
    piece = Surface()
    rows = [piece.add(points, matter, tint=tint) for points in edges]
    for a, b in zip(rows, rows[1:]):
        piece.bridge(a, b, closed=False)
    return piece


def trim(top, level, y, rows, inner, seated):
    """What the plain cut lacks: an open front, lapels, a shirt collar, the bib and straps of dungarees, a hood."""
    pieces = []
    chest = Mold(rows[:[r["name"] for r in rows].index("collar") + 1], level)
    fine = level == 0

    def collar_band(low, points, wide, tall):
        """A turned-down collar: up from the neck, over, and out. It is open in front, where its points hang."""
        n = 11 if fine else 7
        turn = np.linspace(-1, 1, n) * (np.pi - .30)
        ahead = ease(-np.cos(turn), .3, 1.)[:, None]
        base = np.column_stack([np.sin(turn) * .0705, .0115 + np.cos(turn) * .0615, 1.478 + y + np.cos(turn) * .014])
        away = np.column_stack([np.sin(turn), np.cos(turn), np.zeros(n)])
        top = base + away * .001 + (0, 0, tall)
        fall = base + away * (wide + .004 * ahead + (0 if fine else .004)) + (0, 0, low) + ahead * (0, -.008, -points)
        return strip([base - away * .009, top, fall], TOP)

    if top in ("blazer", "cardigan"):
        low, wide = (1.17, .052) if top == "blazer" else (1.22, .046)
        heights = chest.heights(low + y, 1.4645 + y)
        edge = np.interp(heights - y, (low, 1.40, 1.464), (.002, wide, wide + .004))
        pieces.append(strip([chest.front(np.array((-1, 0, 1)) * w, np.full(3, z), .0035)
                             for w, z in zip(edge, heights)], INNER, inner))
        if top == "blazer" and level < 2:
            for side in (1, -1):
                across = np.interp(heights - y, (low, 1.36, 1.43, 1.464), (.004, .05, .036, .02))
                pieces.append(strip([chest.front(side * np.array((w - .001, w + more))[::side], np.full(2, z), .007)
                                     for w, z, more in zip(edge, heights, across)], TOP))
            pieces.append(collar_band(-.019, .008, .02, .018))
    if top in TAILS and not seated:
        hem = rows[[r["name"] for r in rows].index("hem")]
        wide, (ahead, behind), n = hem["w"], hem["y"], DETAIL[level]["around"]
        piece, last = Surface(), None
        for z, more in ((TAILS[top] + .004, -.006), (TAILS[top], .007), (hem["z"][0] + .012, -.004)):
            if more < 0 and z < .87 and level == 2:
                continue
            now = piece.add(around(row(z, wide + more, ahead - more, behind + more), n), TOP)
            if last is not None:
                piece.bridge(last, now)
            last = now
        pieces.append(piece)
    if top == "shirt" and level < 2:
        pieces.append(collar_band(-.012, .024, .018, .02))
    if top == "dungarees":
        along = np.array((-1, -.82, -.5, 0, .5, .82, 1) if fine else (-1, -.7, 0, .7, 1))
        pieces.append(strip([chest.front(along * np.interp(z - y, (1.115, 1.2, 1.325), (.124, .112, .102)),
                                         np.full(len(along), z), .0075) for z in chest.heights(1.115 + y, 1.325 + y)], BOTTOM))
        if level < 2:
            at = {name: k for k, name in enumerate(chest.names)}
            pit, top_row, yoke = at["armpit"], at["shoulder"], at["yoke"]
            path = ((.56, pit), (.62, pit + .5), (.72, (pit + top_row) / 2), (.95, top_row), (1.57, yoke - .15), (2.2, top_row),
                    (2.6, (pit + top_row) / 2), (2.9, pit), (3.0, pit - .8))
            for side in (1, -1):
                middle = np.array([chest.at(side * turn, k) for turn, k in path])
                out = middle - (0, .012, 1.30 + y)
                middle += out / np.linalg.norm(out, axis=1)[:, None] * (.012 if fine else .015)
                pieces.append(strip([m + np.array([(-.015, 0, 0), (.015, 0, 0)]) for m in middle], BOTTOM))
    if top == "hoodie" and level < 2:
        turn = np.linspace(-.72, .72, 9 if fine else 5) * np.pi
        fat = np.cos(turn / 1.47) ** .6
        pieces.append(strip([np.column_stack([np.sin(turn) * (.064 + out * fat), .018 + np.cos(turn) * (.062 + out * fat),
                                              1.497 + y + up * fat + np.cos(turn) * .012])
                             for out, up in ((.0, .004), (.03, .022), (.056, -.02), (.04, -.075), (.0, -.07))], TOP))
    return pieces


def person(name, level):
    """Every surface of one look at one level, with the colours a plain viewer shows."""
    look = LOOKS[name]
    build, top, lower, style, pose, colours = look
    seated = pose == "sit"
    y = -DROP if seated else 0.
    tones = dict(zip((TOP, INNER, BOTTOM, SHOE, HAIR, SKIN), map(srgb, colours.split())))
    detail = DETAIL[level]
    body = Surface()
    body.extras = []
    rows = torso_rows(build, top, lower, seated)
    for r in rows:
        if r["matter"] in (SKIN, INNER):
            r["tint"] = tones[r["matter"]]
    ids, holes, last = trunk(body, rows, detail, lambda p, r, n: features(p, r, n, style not in ("bob", "long")))
    body.cap(last, (.007, .007, .02)[level])
    if lower in ("skirt", "dress"):
        body.cap(ids["lowest"][::-1])
    legs(body, ids["lowest"], look, detail, seated, tones[SKIN])
    for hole, side in zip(holes, (1, -1)):
        arm(body, hole, side, look, detail, seated, tones[SKIN], tones[INNER])
    pieces = [("body", body), ("body", shoes(level, seated, build == "slim", tones[SHOE]))]
    pieces += [("body", p) for p in body.extras + trim(top, level, y, rows, tones[INNER], seated)]
    pieces += [("hair", p) for p in hair(style, level, y, tones[HAIR], tones[SKIN])]
    pieces += [("face", p) for p in face(level, y, tones[SKIN], tones[HAIR] * .8)]
    out = []
    for kind, piece in pieces:
        a = piece.arrays(weld=kind == "hair", sharpest=(.3, .1, -.4)[level])
        a["kind"] = kind
        for matter in (TOP, BOTTOM):
            a["tint"][a["matter"] == matter] = tones[matter]
        pictures(a, top, y)
        out.append(a)
    return out


def pictures(a, top, y):
    """How much of a picture shows on each vertex: all on skin and cloth that faces forward, none at the sides.

    Which part of the picture needs no numbers of its own. It follows from the place, as the README's frames say.
    """
    p, facing, body = a["points"], -a["normals"][:, 1], a["limb"] == BODY
    skin = (a["matter"] == SKIN) & (a["limb"] == HEAD)
    a["front"][skin] = ease(facing[skin], .12, .6) * ease(p[skin, 2] - y, 1.505, 1.53)
    worn = (BOTTOM,) if top == "dungarees" else (TOP, INNER, TRIM)
    cloth = np.isin(a["matter"], worn) & body & (p[:, 2] - y > .76)
    a["front"][cloth] = ease(facing[cloth], .05, .55)
