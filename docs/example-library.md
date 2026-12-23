# Find an example and make it your own

A local Greenware wheel and the [checkout](../examples/README.md) contain the same editable
programs. Start with a short edit. The bench supports follow the seat width, so a wider
seat gives you both a visible change and a contact check.

```sh
greenware examples --query bench
greenware examples --copy example:trailstop/bench --out programs
greenware build --program programs/trailstop/bench.gw.py --out first
greenware build --program programs/trailstop/bench.gw.py --params '{"width":1.8}' --out wider
greenware check --bundle wider/bench --against first/bench
greenware measure --bundle wider/bench --contacts
```

Inspect the sheet in each bundle and the report of what touched. To make a permanent
change, open `programs/trailstop/bench.gw.py`, edit its parameters or shape, and rebuild.
Use a fresh output directory when you want a comparison.

## Pick a reference for the job

Use `greenware examples --tag showcase` for finished visual references. Five scenes and Bane have nine
editable starting points. The Gallery of Tides is self-contained architecture. Aurelian and
Meridian Anchorage are separate programs for the ship and its berth. Dove Wash is a desert road
with a motorcycle. Saltline is a seaside town. Its two characters, Redline and Afterglow, build on
their own. The Pump Vault is an environment, and `example:bane` is the character shown in it.
Bane is fan art of a third-party character. He is unaffiliated with and unendorsed by the
character’s owner. Greenware’s software and CC0 licenses exclude him, and no license is claimed or given.

Use `greenware examples --tag technique` to learn a particular operation. The walking surveyor demonstrates clothing
and motion. It is a simple rigging study. The mail truck teaches wheel placement and steering.
The pioneer broadleaf is a standalone study of leaf coverage at a distance. It shares
a folder with Frostwater and can be built on its own. Choose these examples for their
implementation. Use your own brief to judge art direction.

Use `--tag component` for a part of a larger workshop, such as a carved lion, a brick vault
or a reed bed. Open its parent scene to see how it fits. The plain list puts the first two
groups up front. Search, the component filter and `--json` retain all entries. The SDK and
discovery return the `purpose` and tags, including for exact IDs. An exact title or ID takes
priority over the order above.

## Choose a workshop

```sh
greenware examples
greenware examples --tag starter
greenware examples --tag scene --json
greenware examples marble lion
greenware discover --kind example --query rig
greenware discover --ids example:gallery/lion
```

A query matches all the words across the title, ID, entry path, tags, description and
suggested edit. Those come first. If there are only a few, related examples follow, so `bike`
shows the motorcycle and then the cars. When no example holds your words, you get the closest in
meaning: `automobile` finds the hatchback. Each result says which kind it is, and a close one may
not fit. The search runs offline from a small word table in the package. Tags match exactly. Use `--json` for the files, requirements, workshop
digest and editing notes. Plain discovery keeps its usual focus on authoring commands.
Ask explicitly for examples to search these programs. The `discover` operation offers
the same search and exact IDs on MCP. An agent can inspect the contract without
running any example. Initiate copies locally with the SDK or CLI.

To read the code first, give `source` the ID. A helper is `example:` and its path from
the contract's `files`. Both work on MCP, so an agent without a command line can learn
from an example and write its own program.

```sh
greenware source --program example:gallery/lion
greenware source --program example:gallery/statuary.py --find "def "
greenware source --program example:gallery/lion --params
```

```python
from greenware import discover, examples

scenes = examples.search(tag="scene")
lion = examples.search("marble lion")[0]
details = discover(ids=[lion["id"]]).entries[0]["contract"]
program = examples.copy(lion["id"], out="programs")
print(program, details["edit"])
```

The SDK returns the absolute path to the copied entry. This example creates
`programs/gallery/lion.gw.py`, `programs/gallery/statuary.py` and the rest of the
gallery in one operation. You can now build the lion alone or assemble the surrounding
gallery. To remix it in another project, keep the folder together.

```sh
greenware build --program programs/gallery/lion.gw.py --params '{"detail":"runtime"}' --out sculpture
greenware build --program programs/gallery/tides.scene.gw.py --params '{"exhibits":"lions"}' --out hall
```

Choose a different output parent to keep a second copy. An existing workshop is
left untouched, even if the requested entry is different. For example, after copying
the lion, the griffin is already at `programs/gallery/griffin.gw.py`. Inspect Python
before building it. Searching and copying read data only.

## Requirements

The `requires` list applies to the selected build. A copied folder may contain
other programs with additional requirements.

- `solids` means the Greenware solids extra for exact rounding and chamfering.
  The work light, visitor station and Aurora Pass trolley use it.
- `skin` means the Greenware skin extra for the porter's smooth weights.
- `node` requires Node.js on PATH for the porter's mesh reduction. The pinned
  meshoptimizer archive ships in the local wheel.
- The full Aurora Pass scene needs all three. If using a local wheel, select
  its extras when installing, for example `python -m pip install "./path/to/greenware.whl[skin,solids]"`
  with the actual wheel filename. In a checkout, use the locked setup.
- A blank requirements list means the default Greenware installation covers that entry.
  Building and drawing still require Greenware's normal graphics environment.

The library contains original program source and workshop guides. Browser viewers,
host lighting effects, generated models, external assets, and checkout-only documentation
stay separate. A workshop README can refer to those optional checkout materials.
Use the copied path instead of the checkout path in its build commands.

## Decide what belongs in the library

- **Showcase** is a visual recommendation. Look at the whole piece, details and the back,
  then inspect the optimized result in the intended viewer. Try a real edit and check that
  the new shape and its neighbours still work. Link the matching program and viewer.
- **Technique** teaches a specific operation. Name it, give an edit the reader can try
  and say what to inspect. Keep a simpler study when it makes that operation easier to see.
- **Component** is a part used by a larger build. Check that the enclosing scene actually
  places it and copy the helpers it needs. A standalone experiment belongs with techniques.

If two studies teach the same operation, improve the clearer one before adding a new entry.
A passing build alone cannot justify putting an example in the showcase.

## Refresh the installed examples

Edit the original programs under [examples](../examples/). The [index](../examples/index.json)
names every allowed Python file and workshop README. List helpers alongside entry files
and give each buildable program an ID, title, tags and a useful edit. A scene and its
assets can share the same workshop. Keep IDs stable when revising a program.

```sh
python scripts/pack_examples.py
python scripts/pack_examples.py --check
```

The packer reads only named text files. The check compares every archive member
with the inventory and source, including each workshop's SHA-256. The digest covers
sorted relative paths and LF-normalized source bytes separated by zero bytes.
Change the source or a helper, refresh the archive, and rebuild the local wheels.
The Python and native wheel checks require the same snapshot.
