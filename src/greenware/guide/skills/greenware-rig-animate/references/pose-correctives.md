# Correct a surface in its poses

Experimental: names and results may change between releases.

Use these when the part is right at rest and wrong when it bends, and neither better weights nor helper bones mended it.
They are NumPy helpers in `greenware.motion`, and `posed` is in `greenware.measure`. They take positions from
`deform(...)` or a built clip and return measurements or offsets. Greenware does not put the offsets in a bundle: add
them as shape keys in the engine.
`discover("deformation correctives")` gives the signatures of those in `greenware.motion`, and `help(posed)` the rest.

| Question or fault | Use |
| --- | --- |
| Where does the pose squeeze or stretch the skin? | `correctives.principal_stretches`, `correctives.area_change` |
| How much volume does the joint lose, and how far do its seams open? | `posed.posed_volume` |
| Where does the skin newly pass through itself, and does it show? | `posed.new_crossings` |
| Does cloth show a camera its inside? | `posed.inside_out` |
| Has cloth left the skin it lay on? | `posed.cloth_drift` |
| Which two bones pull the skin apart? | `posed.pulled_apart` |
| How far is this pose from the one I want, and where? | `correctives.deformation_error` |
| How should each region move? | `correctives.regional_residuals` |
| A thin triangle flickers | `stability.stabilize_offsets` |
| A crease is too sharp in several poses | `folds.fit_fold_limits` (the `runner` extra) |
| A strand looks shorter half way through its bend | `guides.fit_guide_bend` |

## Work in this order

1. Take the body's own travel and turn out of the positions first, for example with the pelvis as the frame for a
   thigh. Otherwise they count as deformation.
2. Measure the straight limb, the deepest bend and two poses between. Read the smallest stretch as well as the
   largest: an unchanged area can hide a squeeze one way and a stretch the other.
3. Check that the pose is one a body can reach and that the thigh turns with the knee. Mend the weights, then try
   helper bones, before you add offsets. Where the skin has already folded through itself, no small offset opens it.
   Smoothing does not either: push each wall back to its own side of the plane that halves the bend.
4. Free only the region at fault. Hold contacts, seams, open edges and creases that belong there.
5. Read what is left: `after` for folds, `remaining` and `max_edit` for thin triangles. The target can be missed.
6. Ask one question at a time. Less stretch can come with a lost volume, more crossings or a sleeve that leaves the arm.
7. Test poses the fit has not seen, with the normals computed again, then look for contact with clothing.
