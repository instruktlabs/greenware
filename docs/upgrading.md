# Upgrade notes

This page lists what can change in your project when you move to a newer Greenware. To install the new version, see
[Switch an existing install](installation.md#switch-an-existing-install). Then
[refresh each workspace](workspaces.md#after-a-move-or-an-upgrade).

## From 0.1.7 or earlier to 0.1.8

### Normal maps now follow glTF

A normal map's green channel says how far the surface leans up the picture. In Greenware 0.1.7 and earlier, its own
pictures, three.js, Blender and Unreal showed green the other way round, so a correct map could turn bumps into dents.
Now green above 128 leans towards the picture's first row, as in other glTF tools.

This only affects assets with a normal map. It does not change the fingerprint of any other asset.

1. **Find the programs.** Search yours for `normal_map` and `normal_maps`.
2. **Check each map's green channel.**
   - If you inverted a correct map only to make it look right, take that step out.
   - If the map has green pointing down, as DirectX maps do, invert it once: `normal[..., 1] = 255 - normal[..., 1]`.
     Such a map looked right in 0.1.7 without this.
   - If you turn the map's rows with `[::-1]` to stand it upright on a box or cylinder, invert green once for that too.
3. **Build again and look.** Put a light across the surface: a raised detail is bright on the side facing the light.
   The asset gets a new fingerprint, so review it and save it as a new version. A GLB you already exported keeps the
   old direction until you build it again.
4. **Update the engine helper and import again.** [Get the helpers](installation.md#get-the-engine-helpers) that come
   with the new version. Blender and Unreal make a corrected material beside the old one. In Unreal, copies you already
   placed keep the old one, so [rehearse the update](engines.md#rehearse-an-update) before you replace them.

We checked the new direction in three.js, Godot, Blender and Unreal static meshes. Unity and skinned meshes in Unreal
have not been checked yet, so look at those closely.

### OpenCV is now installed with Greenware

Greenware uses `opencv-python-headless` to compare pictures. If your environment already has `opencv-python` or an
`opencv-contrib` package, the two overwrite each other. Run `greenware doctor`, and follow
[the repair steps](vision.md#if-opencv-does-not-load) if it reports this.
