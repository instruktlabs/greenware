# Break a solid into two pieces that fit

Experimental: names and results may change between releases.

`break_apart` takes a closed solid and gives two closed pieces. Their broken faces match corner for corner, so the
pieces fit together with no gap. Each broken face can have a material of its own, such as the pale wood inside an old
plank.

Save this as `programs/plank.gw.py`:

```python
from greenware import Asset, box
from greenware.geom.breaks import break_apart

PARAMS = {"show": "whole", "seed": 4, "density": 700.0}  # show is whole, snapped, left or right


def build(p):
    a = Asset("plank")
    a.material("old_wood", base_color="#75624d", roughness=.9)
    a.material("fresh_wood", base_color="#d9b98a", roughness=.8)
    plank = box(1.2, .14, .025)
    left, right = break_apart(plank, at=(.1, 0, 0), along=(1, 0, 0), rough=.05, grain=(1, 0, 0), facets=10, seed=p.seed)
    if p.show == "whole":
        a.part(plank, group="whole", material="old_wood")
        a.collision(["whole"], shape="box")
        a.gameplay(mass_kg=p.density * 1.2 * .14 * .025)
        return a
    pieces = {"left": (left, -.6, .1), "right": (right, .1, .6)}
    shown = pieces if p.show == "snapped" else [p.show]
    for name in shown:
        piece, start, end = pieces[name]
        a.part(piece.outside, group=name, material="old_wood")
        a.part(piece.broken, group=name, material="fresh_wood")
        a.collider(box(end - start, .14, .025), name=name + "_body", at=((start + end) / 2, 0, 0))
    a.gameplay(mass_kg=p.density * sum(pieces[name][0].volume for name in shown))
    return a
```

## Choose the break

- `at` is a point the break goes through, and `along` is the direction square to it. The first piece lies behind, and
  the second ahead.
- `rough` is how far the broken face may stand off that plane, either way, in metres. 0 breaks it flat.
- `grain` is the direction the grain runs. With it the face is long, uneven splinters. Without it the face is coarse
  and faceted. It can lie up to 60 degrees from `along`.
- `facets` is about how many facets go across the widest side of the break.
- `seed` is a whole number. Another one gives another break. Everything else stays.

These are places to start. Look at the broken end before you keep it.

| Material | `rough` | `grain` | `facets` |
|---|---|---|---|
| Wood, snapped across | once or twice its thickness | the way the wood grew | 8 to 12 |
| Stone, plaster, concrete | about a tenth of its width | leave it out | 5 to 8 |
| Brittle plastic, glass | a hundredth of its width, or less | leave it out | 3 to 5 |

## Give the broken face its own material

Each piece has three shapes and a volume.

- `outside` is what was already the surface. It keeps the solid's texture coordinates, normals, colours and named
  values.
- `broken` is the broken face. Its texture is laid on from the nearest side, and the same spot has the same
  coordinates on both pieces. On the sides of splinters, V runs along the break's direction.
- `solid` is both together, as one closed part with one material. Where the solid has vertex colours or named values,
  its broken face is white and 0.
- `volume` is in cubic metres. Multiply it by your material's density, in kilograms for each cubic metre, for
  `mass_kg`. The 700 above is a placeholder.

`outside` and `broken` are each an open sheet, and only the pair is closed. `measure` lists them as open parts, and
`targets(closed=...)` refuses them. Use `solid` where you need that check.

## Swap the whole for its pieces

Nothing breaks by itself. Build the whole and the pieces, and let the game swap them.

**Pieces that fall.** Build one bundle for each, so that each has its own collider and mass.

```sh
greenware build --program programs/plank.gw.py --out out/whole
greenware build --program programs/plank.gw.py --params '{"show":"left"}' --out out/left
greenware build --program programs/plank.gw.py --params '{"show":"right"}' --out out/right
```

Every piece keeps the whole plank's origin. So put both where the plank is, turn them as it is turned, give them its
speed, and take the plank away in the same frame. In three.js, with `plank` the object that holds the whole:

```js
const load = (name) => loadBundle(new URL(`/out/${name}/plank/`, location.href), "plank.gw.json");
const pieces = await Promise.all(["left", "right"].map(load)); // before it breaks, so that nothing waits

function snap() {
  for (const piece of pieces) {
    const holder = new THREE.Group();
    holder.position.copy(plank.position);
    holder.quaternion.copy(plank.quaternion);
    holder.add(piece);
    scene.add(holder);
  }
  scene.remove(plank);
}
```

Make a physics body for each holder from that piece's `gameplay.collision` and `gameplay.mass_kg`. Take its centre of
mass from the collider, because the origin is the whole plank's.

**Why boxes.** A hull reaches the tips of the splinters. Two fitted hulls overlap, and the physics would throw the
pieces apart. The boxes here stop at the break and only touch.

**Pieces that stay where they are.** Build `show` as `snapped`, and swap that one bundle for the whole. It has a
collider for each piece. Use `at=` and `turn=` on the parts and the colliders to let one end hang. Its two pieces are
one model and cannot move apart.

**Damage states.** `gameplay(damage={"whole": ["whole"], "snapped": ["left", "right"]})` keeps both versions in one
model, and the three.js, Godot, Blender, Unity and Unreal importers switch what is shown. Roblox Studio and s&box refuse
such a model. **The states share one collision.** A collider cannot belong to a state, so the snapped plank still blocks
as the whole one does. Use states for a rail that cracks and stays up, with `a.collider(...)` left without `on=`. For
pieces that need their own colliders, use separate bundles.

`slot()` does not help here. Swap slots are for clothes on an asset with bones, and damage states need one without.

## What it does not do

- **It makes two pieces.** The break crosses the whole solid as a plane would. Where that leaves a third piece it is
  refused, and the message gives a `rough` that leaves two if there is one. To break one leg of a table, break the leg
  before you `join` it on.
- **Breaking a piece again** works: pass its `solid`. The first broken face then belongs to the new piece's `outside`.
- **It does not look for the weak spot** or know how hard the knock was. You choose the place.
- **Both pieces are drawn at full detail at every distance.** A round solid's far levels lose sides, and its pieces do
  not. Use `drop()` in `levels()` for a group that nobody needs to see from far away.
- **A small solid far from its origin** can be refused, because corners are 32-bit numbers and a face comes out too
  thin. Model it near its own origin and place it later.
- **A flat break along one of the solid's own faces** may be refused. Move `at` by a millimetre.
