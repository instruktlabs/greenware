# Bane (fan art)

**This is fan art of a third-party character.** It is not affiliated with or endorsed by the character's owner. Greenware claims no license over it and gives none. The Apache 2.0 license and the CC0 dedication that cover the other examples leave out this folder and the model built from it. If you own the character and want it taken down, [open an issue](https://github.com/instruktlabs/greenware/issues).

He is the figure who stands in the [Pump Vault](../pumpvault/README.md). His program is here as a reference for building a clothed, masked character with a skeleton and actions. It is one way to do it. The [Surveyor](../surveyor/README.md) is a much smaller character to learn from first.

## Build him

He needs the `skin` extra. A full build takes a minute or two.

```sh
python -m pip install "greenware[skin]"
greenware examples --copy example:bane --out programs
greenware build --program programs/bane/bane.gw.py --out out/bane
```

| Parameter | Default | What changes |
| --- | --- | --- |
| `section` | `all` | Build only `torso`, `legs`, `portrait` or `hands`, or several with commas between them. |
| `wardrobe` | `true` | The mask, vest, belt, trousers, boots and wrist guard. |
| `finish` | `pbr` | `study` gives each material one flat colour and builds faster. |
| `rigged` | `true` | `false` leaves out the skeleton and the actions. The hidden triangles stay, so this one has about 345,000 instead of 175,000. |

## Read the program

1. [frame.py](frame.py) places the joints and sockets in millimetres. The body, the clothes and the skeleton all measure from it.
2. [assembly.py](assembly.py) gathers the pieces. Each of `torso`, `legs`, `portrait` and `hands` has an `anatomy` function and a `costume` function.
3. [physique.py](physique.py) moves the clothes with the chest and shoulders, so a change to the body carries the vest along.
4. [figure_rig.py](figure_rig.py) makes the bones and sets how far each one pulls every point. The loose clothes follow a softer version of the body's own weights.
5. [direct.py](direct.py) holds the nine actions. `Stand`, `Walk`, `Run`, `Guard` and `Challenge` repeat. `Jump`, `Strike`, `Slam` and `Crouch` play once.
6. [finish.py](finish.py) picks each material's fabric, leather or skin. [atlas_apply.py](atlas_apply.py) puts them into a few shared pictures so a game draws him in few calls.
7. [reduction.py](reduction.py) removes triangles that do not show. Its list fits the pieces as they are. A piece whose triangles you change keeps all of them, and the build names it.
