# Blend between far levels

An asset with far levels swaps one mesh for a coarser one as the camera moves away. A swap in one frame can show as
a small jump. Add `blend=True` and each level can slide into the next one first, so nothing changes at the swap.

```python
a.levels(3, body=simplify(.5), knob=drop(2), blend=True)
```

Every level that has a next one then stores three more values on each vertex. They say what the vertex becomes when
the next level takes over:

| glTF attribute | Value |
| --- | --- |
| `_NEXT_POSITION` | place, in the same node's frame as `POSITION` |
| `_NEXT_NORMAL` | normal, in the same frame |
| `_NEXT_TEXCOORD_0` | texture coordinate |

They add 32 bytes to a vertex before compression. An asset built without `blend=True` is unchanged.

## Play it

In three.js call [`blendLevels`](../importers/greenware-three/README.md#blend-between-far-levels) before each render.
The other importers load a blended asset but swap its levels at once.

To play it in another engine, mix each pair in the vertex shader before skinning:

```glsl
vec3 place  = mix(POSITION, _NEXT_POSITION, blended);
vec3 normal = normalize(mix(NORMAL, _NEXT_NORMAL, blended));
vec2 uv     = mix(TEXCOORD_0, _NEXT_TEXCOORD_0, blended);
```

Raise `blended` from 0 to 1 as the camera nears the distance where the next level takes over. It must reach 1 there.
The new level then starts at 0. Mix all three: a texture smears if only the positions move.

## See how close it comes

The sidecar's `blend` lists the levels that blend and how far each finished blend is from the next level, in metres:

```json
"blend": {"levels": [0, 1], "gap_m": [0.0, 0.0012]}
```

The gap is measured both ways between the two surfaces, at the corners and the middles of their triangles. Zero means
that they match.

| Part | Finished blend |
| --- | --- |
| `simplify()` | The next level, triangle for triangle. In rare cases no exact match is found and `gap_m` says how far off it is. |
| Round and growing shapes, such as `ellipsoid`, `cylinder`, `tube` and `ribbon` | The next level's surface |
| The same mesh at both levels, such as a plain `box` | Unchanged |
| `sweep`, a rounded `box`, `bevel` and Booleans, when the next level draws them coarser | The closest point of the next level. Usually not exact. |
| A part that the next level leaves out | Shrinks into the surface it sits on |
| A part that `replaces()` swaps | Closes onto its stand-in and keeps its own texture coordinates |

With `blend=True` each `simplify()` level is reduced from the level before it. Otherwise every level is reduced from
full detail. The far levels of the same program can differ a little between the two.

## Know the limits

- **Poses.** A vertex keeps its own bone weights as it slides. The match is measured at rest and can be slightly off
  in a strong pose.
- **Vertex colours and named values** do not blend. They change at the swap.
- **Texture seams.** A vertex that would have to cross a seam keeps its texture coordinate.
- **Crossed cards.** The level before a [`card()`](authoring.md) does not blend, because flat pictures share no
  surface with the model.
