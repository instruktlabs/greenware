# From a brief to a revision

Start with [the bench](../README.md#build-a-bench) or a [new workspace](workspaces.md).
In a workspace, the code you edit lives in `programs/`. The review copies under `out/`
are replaceable. A saved revision in the [collection](collections.md) keeps the version
you actually approved.

## A brief for a fresh agent

> Make a two-person trail bench with a 1.4 m seat and a 45 cm seat height. Give the
> game a left and a right sitting point and simple collision. Keep it under 5,000
> triangles near the camera. Show the front and side. Then widen it to 1.8 m for a
> second location, keep both sitting names and tell me what moved.

Give the agent the path to the workspace and the intended engine. Keep code and dimensions
in the brief separate from appearance decisions. Ask for the generated picture, the path
to the complete bundle and the result of a real import.

## Find the right operation

The Python SDK, CLI and MCP share an operations table. MCP offers a subset based on the
workspace targets and server options. A client can also limit the tools it shows.

| Question | CLI | Python or MCP operation |
|---|---|---|
| Which workspace and libraries am I using? | `greenware discover --capabilities` | `discover(capabilities=True)` |
| How do I create an asset? | `greenware discover --ids api:asset` | `discover(ids=["api:asset"])` |
| How do I plant on slopes? | `greenware discover --ids technique:terrain` | `discover(ids=["technique:terrain"])` |
| What did I actually build? | `greenware measure --bundle out/bench --detail full` | `measure(bundle="out/bench", detail="full")` |
| Is the saved copy reproducible? | `greenware check --bundle out/bench` | `check(bundle="out/bench")` |

Run commands with `--json` for a machine-readable result. A refusal has a code, an explanation
and a next step. Read the specific refusal before retrying. When a client shows only a path
to a picture, open that file before judging the model.

## Write the smallest useful program

Save this as `programs/stool.gw.py` in a workspace. The file and asset names agree. Coordinates
are metres. Boxes are centred. A positive Z offset of half the part height puts its bottom
on the ground. The front faces −Y.

```python
from greenware import Asset, box

PARAMS = {"height": 0.45, "paint": "#19655c"}


def build(p):
    stool = Asset("stool")
    stool.material("paint", base_color=p.paint)
    seat = stool.part(box(.42, .36, .04), at=(0, 0, p.height - .02),
                      group="seat", material="paint")
    h = p.height - .04
    for x in (-.16, .16):
        stool.part(box(.045, .31, h), at=(x, 0, h / 2),
                   group="leg", material="paint")
    stool.attach("sit", on=seat, at=(0, 0, .02))
    stool.collider(box(.42, .36, p.height), name="body", at=(0, 0, p.height / 2))
    stool.targets(triangles={0: 60})
    return stool
```

```sh
greenware build --program programs/stool.gw.py
greenware measure --bundle out/stool
greenware check --bundle out/stool
```

Read the side view in `out/stool/sheet.png` and the measured `sit` position. The three boxes
use 36 visible triangles. The extra collision box does not draw. Compare the original with
a taller stool from the Python SDK, launched in the same folder.

```python
import greenware as gw

study = gw.build(program="programs/stool.gw.py", params={"height": 0.55}, out="studies")
report = gw.measure(bundle=study.bundle)
print(report.levels[0]["bounds_m"], report.attachments)
print(gw.check(bundle=study.bundle, against="out/stool").ok)
```

With MCP, call `build` with `{"program":"programs/stool.gw.py","params":{"height":0.55},"out":"studies"}`.
Read its `bundle` field and pass that value to `measure` and `check`. Inspect the returned PNG or
open `studies/stool/sheet.png`.

## Build a folder of programs

`build_many` builds many programs in one call. Greenware loads once for all of them, and a program that is
refused does not stop the rest. It is experimental: names and results may change between releases.

```sh
greenware build_many --programs programs/props
greenware build_many --programs "programs/props/*.gw.py" programs/stool.gw.py --out studies
```

In Python the first is `greenware.build_many(programs=["programs/props"])`, and over MCP it is `build_many` with
`{"programs":["programs/props"]}`. Give files, folders or patterns. A folder gives the programs directly in
it. Leave `programs` out to build every program directly in `programs/`.

The answer has one row for each program, in the order asked, and the totals:

| Status | What happened |
|---|---|
| `built` | The bundle was written, as a `build` of that program alone writes it. |
| `unchanged` | `out/<asset>/` already held what a build would write, so nothing was drawn or written. |
| `refused` | The row has the error and the next step a `build` of it alone gives. The last good bundle stays. |

`ok` is false when any program was refused, and the command line then exits with code 2. A row counts a build's
warnings. Build that program alone to read them. A report over its limit leaves out unchanged rows first and
names them in `not_shown`.

Programs run one at a time. When they are independent of each other, set `GREENWARE_SCENE_JOBS` to 2, 3 or 4 to
run that many side by side, [as a scene does](terrain.md). Drawing still goes one bundle at a time. A
run you stop leaves every finished bundle whole, and the next run finds those unchanged.

What it does not do:

- An unchanged program still runs, because only its result shows that nothing changed. The drawing, the
  measuring, the pictures and the writing are what it saves. A scene is always built.
- Every program is built with its own defaults. For other values, use `build` with `params`.
- Two programs that write the same `out/<asset>/` are refused before anything runs. Build one of them in another call
  with its own `out`.

## Inspect the shape in clay

Try a blockout while the large forms are still cheap to change. In the stool program above,
leave out `stool.material("paint", base_color=p.paint)` and keep `material="paint"` on the
parts. A name is enough to build. Add the material definition once the shape works.
Can you read the silhouette from the front? Is the seat deep enough in profile?
Check the top view for spacing and look across the joints from opposite corners. Measure
a suspect gap before changing it. For a part with `moves=`, look at both ends of its joint too, for example
`picture(bundle, pose={"lid": 95})`. When the proportions work, spend time on bevels, paint,
UVs, texture atlases and material maps.

```sh
greenware build --program programs/stool.gw.py --out blockout
greenware picture --bundle blockout/stool --clay
```

Restore `stool.material("paint", base_color=p.paint)` and rebuild. Use the first
camera file to keep the size and angles fixed when you compare the two versions.

```sh
greenware build --program programs/stool.gw.py
greenware picture --bundle out/stool --cameras blockout/stool/pictures/clay.cameras.json --no-follow --name painted
```

The SDK call is `greenware.picture(bundle="out/stool", clay=True)`. Over MCP use
`picture` with `{"bundle":"out/stool","clay":true}`. The default outputs are
`pictures/clay.png` and `pictures/clay.cameras.json`. A scene gives eight views
around its placements. An asset gives four orthographic views and two perspective views.

| What you need to see | Options for `picture` |
|---|---|
| Every side, including underneath | `--clay --kind sides --name underside` |
| A turn around the model and each view as a file | `--clay --kind orbit --each --name turn` |
| The far levels and a rig's test pose when present | `--clay --kind sheet` |
| A single group, such as the seat | `--clay --kind parts --parts seat --name seat` |

For `--kind sheet`, open the file named in the answer. A sheet has no camera file.
Repeat with `--kind sheet` alone to check the finish. On camera views add `--clay`
on each gray replay. Omit it to see the finish.
Use `--no-follow` to lock the old framing or let the camera follow a moved part. Give each
comparison a different name. A repeat with the same name replaces the earlier pictures.

Clay substitutes one opaque, non-metallic surface under the regular light. It ignores
vertex colours, maps, glow, transparency and cutouts. A leaf card shows the entire
card and glass looks solid. Check those again in the normal view. The preview cannot
change the build, its fingerprint or what the engine imports.

For fine relief, take a close camera view from each side and one looking along
the surface. A custom camera compares shadow depth at each contributing texel.
This reduces false triangular shadows on curved parts. A genuine cast shadow
can still fall into a crop from a part outside it. The shadow map spans the
whole asset, so a close crop cannot recover a shadow smaller than a texel.
Inspect the profile before sculpting a seam to match a dark stripe.

### Surface relief and cavities

For shape that changes the outline, build the geometry first. For local shading, give the material
a tangent-space RGB normal map. Store linear data with positive Y up: green above 128 leans towards the picture's first row. Greenware 0.1.7 and
earlier [read it the other way round](upgrading.md#normal-maps-now-follow-gltf). In a flat area use
`(128, 128, 255)`. The renderer uses the UV directions, so inspect the seams with light across them.
Use `normal_scale` to adjust the X and Y components before normalizing. Zero flattens the relief.

A single linear image can supply occlusion in red, roughness in green and metallic in blue.
Reuse that image for both controls to keep one encoded copy. White red-channel values leave
ambient light unchanged. The strength ranges from zero to one. Use a separate sRGB image for
base color and keep directional shading out of it.

An image's first row is V=0, and the built-in shapes put V=0 at the foot. Flip an upright picture before
putting it on a box or a cylinder, or it hangs upside down: `base_map=np.asarray(sign)[::-1]`.

```python
a.material("shell", base_map=color, mr_map=orm,
           normal_map=normal, normal_scale=.7,
           occlusion_map=orm, occlusion_strength=.6)
```

With `a.atlas`, give `normal_maps` and `occlusion_maps` the same names and dimensions per region
as the base images. Reuse the `mr_maps` dictionary for occlusion if packed. Normals need RGB or
RGBA. Greenware generates tangents and splits mirrored charts, carrying the other vertex channels
with them. Check tangents after transfer from a different baker. The generator uses an angle-weighted
orthogonal basis and does not promise bit-identical results with every baker.

To check a baked map against its detailed mesh, use `greenware.measure.normal_maps.normal_map_agreement`
(experimental, with the `skin` extra). A `green` near 0 means that the green channel is flipped.

For a static s&box source export, check the material in the local editor. The normal and occlusion
controls are baked into the respective images. Skinned and animated bundles need another target.

### Tint a texture to a colour you chose

`base_color` multiplies `base_map`, so a navy tint on a brown weave comes out nearly black. Divide by the
texture's own average first, in linear light. Here `weave` is the texture as uint8 RGB:

```python
def linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)

mean = linear(weave / 255).reshape(-1, 3).mean(axis=0)
tint = np.clip(linear(np.array([31, 42, 68]) / 255) / mean, 0, 1)
a.material("jacket", base_map=weave, base_color=tuple(tint))
```

On a weave that averages (.344, .248, .159), navy as a plain tint gives (.005, .006, .009). Divided first, it
gives (.014, .023, .058), which is the colour asked for. Averaging the stored sRGB numbers instead makes it too
bright. A tint stops at 1, so it cannot lighten: sand on this weave stays the weave's own colour. Paint a lighter
texture for that.

### Find a loose part

During the [Pipit truck study](../examples/pipit/README.md) the clay side view showed
daylight under the load bed. All 12 declared joins touched. Neither the tray nor the cab
had a parent link to the frame, so the automatic gap check missed the 158.5 mm gap.

```sh
greenware measure --bundle out/stool --contacts
greenware measure --bundle out/stool --gap 0 1
```

Use `contacts=True` in Python or MCP. The first command groups parts whose drawn surfaces
touch within 0.01 mm at rest. It includes indirect connections through other parts.
The second measures one pair. Look up the IDs again after a change to the part list.
For an assembly with far levels, repeat the contact check with `--level 1` and up.
For a scene, select one bundle inside `assets/`.

Separate sets can be intentional. A package beside a trolley can move independently.
Conversely, two parts can overlap and register contact. The check treats a single mesh
as one part even if it contains separate pieces. It uses the first damage state and
the actual triangles, including cutout cards drawn solid. A final distant tree card
has no individual branches to check. Use an earlier level for those.

### Control the bend of one mesh

Start with Greenware's automatic weights. For a hard crease, an already weighted
surface or a carefully placed joint, supply named columns on the final mesh.
This example holds both ends of a strip while the middle shares the bend.

```python
import numpy as np
from greenware import Asset, mesh

def build(p):
    a = Asset("hinge")
    base = a.bone("base", length=.1)
    a.bone("flap", on=base, length=.1)
    points = [[x, 0., z] for z in (0., .1, .2) for x in (-.04, .04)]
    triangles = [[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]]
    t = np.array([0., 0., .5, .5, 1., 1.])
    strip = mesh(points, triangles, weights={"base": 1-t, "flap": t})
    a.part(strip, group="cloth", material="canvas", on=base)
    return a
```

Every column has one finite share per input vertex, including unused vertices.
Use values from 0 to 1. Up to four may be positive and their sum must be 1 within
a millionth. The mesh stores four bone indices and four shares per vertex.
By default each share is a whole number of 255ths. Use
[`weight_bits=16`](weight-precision.md) for 65,535 steps on close-fitting
layers. Match the precision across every join. Larger remainders get the spare units first. Equal remainders on
these meshes favor earlier bone names in lexical order, so two parts sharing
a seam can agree even when the columns were supplied in a different order.
Use the same source shares and precision on both sides. Converting just one
side to float32 can move a half-step tie by one unit.

`on=` still places the part in its parent's frame. Give `skin()` other groups
only. Finish a cut or bevel before assigning weights. Normal and texture
splits copy the original vertex's weights. A mesh with explicit weights
can keep a sensitive joint intact while neighbouring groups shrink.
For example, `a.levels(3, elbow="keep", sleeve=simplify(.6), seam=drop(2))`
keeps the elbow at full detail and keeps the seam up to its removal at
level 2. Give the group an explicit rule. On a mesh without authored weights
use `simplify()` or drop it at level 1. Retained vertices keep their own
weights even when two sides of a seam touch. Inspection with
`greenware.read(bundle, level=0).part("cloth")` returns the final `joints`
and `weights`. The joints index the built asset's `bones`. Check the sidecar's
`skeleton.weights.authored_parts` for part numbers and inspect the bend in
the engine. A clean rest pose can hide a seam that opens under load.

## Replace a group at a distance

With `a.levels(2, shade=drop(1), shade_far=show_from(1))`, the detailed
shade leaves as its stand-in appears. Keep both rules together. Keeping
the original at every level would draw both shapes at once. Each part
contributes its full narrowest width to the switch distance, even if the two
silhouettes match. A large replacement may only appear when the whole prop
is a few pixels across. A stand-in for the middle distance only can leave again:
`a.levels(3, shade=drop(1), shade_far=show_from(1, until=2))` draws it at level 1 alone. For a nearer switch, remove the stand-in and try
`a.levels(2, shade=simplify(.5))` on a group that supports simplification.

## Know what each check proves

1. **Build.** Read target outcomes, group counts, warnings and far levels. Repeated placements
   count again in the scene's drawn total. Individual asset rows show the cost of one copy.
2. **See.** Use the profile to check alignment, the top view for thickness and a close-up
   for surface detail. Compare silhouettes at distance. A neutral sheet will not reproduce
   the game's world lighting.
3. **Measure.** Attachment points are at rest, in metres. The asset frame has +Z up and
   −Y forward. Each attachment's `gltf` field uses +Y up and +Z forward. Check the live
   socket separately after the game applies its unit conversion, placement and pose.
4. **Rebuild.** On trusted source, `check` compares the published bundle with a fresh build.
   Add `--against` to compare names with an earlier build of the same asset. For a renamed
   remix, [reuse the parent's cameras](collections.md#make-the-second-model). A clean
   rebuild alone cannot tell you whether the design meets the brief.
5. **Import and revise.** Verify the files loaded by the [engine](engines.md), live transforms
   and any project materials. Save, reopen and try a second revision. Keep the previous copy
   available until the revision has passed.

For overlapping layers, check `levels[i].flush_faces`. A warning means two parts
have nearly parallel faces pointing the same way. At least 1 mm² of projected
overlap lies within 0.5 mm along their common normal, or the overlap area could
not be measured. Read the note if the area is unknown. On a tilted panel only
the close portion counts. Inspect that edge in profile before offsetting the
whole panel. Opposite faces touching at a join are fine. To check for a body
showing through a garment, use `asset.inside("body", "coat", fit="worn")`
with the groups from your own model. [Contact](#find-a-loose-part) alone
does not show whether one layer crosses another.

For a tree, run `greenware measure --bundle out/pioneer --detail full`. Compare
`levels[i].silhouette.mean_total_area_m2` across levels. A value of 0.962 in
`area_ratio_to_level_0` means the silhouette covers 96.2% as much area on average
as the original. A branch can move while keeping the same area. Check the same
side views for changes in shape and the height bands for gaps. The ratio is absent
or null if the original area is unavailable or zero. Try the
[pioneer study](../examples/frostwater/README.md#keep-a-tree-full-at-a-distance).

## Fix the first useful failure

| Symptom | Action |
|---|---|
| A part floats or clips | Check its centre, the parent frame and whether it should use `on=`. Inspect a side picture and measure the gap. |
| Triangle budget missed | Inspect `out/<asset>.failed` and reduce costly details. The [bench](../examples/trailstop/README.md) shows a real case. |
| Scene budget missed | Use placement counts to identify repeated costs. The good folder is unchanged. Revise the source before trying again. |
| Surface looks stretched | Inspect [UV density and the checker](family-textures.md). Compare the same face across engines. |
| Plant thins too quickly | Check the outer crown and central cover in the four side views. [Wind and distance](behaviours.md) covers transitions. |
| A measured result differs from the current program | Confirm the bundle and its recorded parameters. A later source edit needs a new build. |
| An imported program needs permission | Use [data-only inspection](program-trust.md) and review the complete input set. |

For more examples see [editing a closed mesh](fairing.md), [emissive materials](glow.md),
[terrain](terrain.md) and the [operation reference](spec.md).
