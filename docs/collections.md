# Keep a revision, remix it and deliver it

A collection is a local directory of reviewed revisions. A **generation** identifies the
published bundle you looked at. A **revision** identifies its saved copy with the credit
you supplied. The program's **source id** links one edit to its parent. Keep the full ids.
A short fingerprint in the terminal helps you recognize a build.

## Start inside a workspace

From the [checkout root](installation.md#work-from-a-clone) with the environment active, build the bench in an
initialized workspace. Keep both programs and output bundles in the workspace if you want
to export earlier source files. Outside one, the ledger can retain credit and identifiers
while the original program bytes are unavailable.

**Windows · PowerShell 7**

```powershell
greenware init --path out/bench-library
Copy-Item examples/trailstop/bench.gw.py out/bench-library/programs/
Set-Location out/bench-library
greenware build --program programs/bench.gw.py
```

**macOS · zsh** and **Linux · bash**

```sh
greenware init --path out/bench-library
cp examples/trailstop/bench.gw.py out/bench-library/programs/
cd out/bench-library
greenware build --program programs/bench.gw.py
```

The remaining examples run inside that folder. Each output name is new. The default
collection is `.greenware/collection` here. To use another, give the same absolute
`--collection` path to each collection command.

## Save what you inspected

Look at `out/bench/sheet.png`, the seat height and the two sitting points. Keep the reviewed
generation in a variable: if a rebuild replaces the folder, the save below refuses a different
generation.

**Windows · PowerShell 7**

```powershell
$review = greenware measure --bundle out/bench --json | ConvertFrom-Json
$review.levels
$review.attachments
$saved = greenware save --bundle out/bench --generation $review.bundle_generation --note "Trail stop, two seats" --json | ConvertFrom-Json
$saved.revision
```

**macOS · zsh** and **Linux · bash**

```sh
greenware measure --bundle out/bench
gen="$(greenware measure --bundle out/bench --json | python -c 'import json, sys; print(json.load(sys.stdin)["bundle_generation"])')"
rev="$(greenware save --bundle out/bench --generation "$gen" --note "Trail stop, two seats" --json | python -c 'import json, sys; print(json.load(sys.stdin)["revision"])')"
echo "$rev"
```

Supply only credit and rights information you know. The existing credit remains. Repeating
the same save gives the same revision. A note or credit change can identify a new revision
even with the same geometry.

## Open a copy safely

**Windows · PowerShell 7**

```powershell
greenware fetch --revision $saved.revision --out inbox/bench
greenware first_look --bundle inbox/bench --out reviews/bench
greenware remix --revision $saved.revision --name overlook
```

**macOS · zsh** and **Linux · bash**

```sh
greenware fetch --revision "$rev" --out inbox/bench
greenware first_look --bundle inbox/bench --out reviews/bench
greenware remix --revision "$rev" --name overlook
```

`fetch` writes the exact saved files to a new folder. `first_look` uses the parts record of an
asset without running its program. The first `remix` lists the file names, known imports and
new path. It creates no destination. A list of imports cannot establish trust. Inspect
the actual code and inputs, including helpers and dependencies. See [program trust](program-trust.md).

For a second sheet in gray, use the same received folder as input.

```sh
greenware first_look --bundle inbox/bench --out reviews/shape --clay
```

Look at the side silhouette, supports and joins. Only the pictures change. Each review
folder holds a game copy that keeps the original finish. To check a reader, use
`matrix` on that copy and [choose an engine](engines.md#read-a-bundle-in-the-game).
For custom angles use `picture` on a complete author bundle after inspection.

## Make the second model

The next commands are for the bench you built and reviewed yourself. For received work, stop
at the preview until the source and its inputs are trusted. `--trust` allows the copy into the
programs folder. A later build can execute that code.

**Windows · PowerShell 7**

```powershell
greenware remix --revision $saved.revision --name overlook --trust
```

**macOS · zsh** and **Linux · bash**

```sh
greenware remix --revision "$rev" --name overlook --trust
```

On any system, inspect the parameters, build the wider blue version and check its history.

```sh
greenware source --program programs/overlook/overlook.gw.py --params
greenware build --program programs/overlook/overlook.gw.py --params '{"width":1.8,"paint":"#20458b"}'
greenware check --bundle out/overlook
greenware source --program out/overlook --params
greenware source --program out/overlook --history
```

For a shape comparison after renaming, reuse the original cameras from the
complete author copy. Use `--no-follow` to compare at the same position and scale.
`check --against` compares two builds of the same asset. For a renamed copy the
camera command accepts the parent name from its recorded history. It still refuses
unrelated names. A saved camera label does not verify a revision.

```sh
greenware picture --bundle inbox/bench --clay
greenware picture --bundle out/overlook --clay --cameras inbox/bench/pictures/clay.cameras.json --no-follow
```

The footer at the bottom of the copy applies the saved values as defaults. The declarations
keep their ranges, units and descriptions. For a permanent colour change, edit the matching
value at the end of the last `_greenware_variant` call. A command-line `--params` choice
affects only one build. Before the first build, `source --params` reads literal defaults
without running the program. When the bundle matches the source, it shows the values used
for that build. To select the exact values of an earlier study, give its author bundle
folder to `source`. This reads the program and its settings together, even after a folder
rename. A runtime copy has no program. Fetch the saved author revision for inspection.
Use the working program file in `programs/` when you edit.

### Refresh a development build after editing Greenware

An editable checkout can change while a notebook, MCP server, file watcher or
test worker keeps an older copy in memory. Greenware computes its implementation
digest once per process from the package's Python and WGSL sources. Even a
comment-only edit to a tool can change the next process's recipe and bundle
generation while the author source and geometry fingerprint stay identical.

When the **Greenware package** changes, restart long-running build and review
processes before checking the same program through multiple routes. For a watch
loop, restart its Python worker when the installed package changes. Ordinary
edits to asset programs and their declared local inputs follow the existing
source tracking path. Keep a stable toolchain while making paired captures.
If two routes disagree, compare the recipe's `toolchain.implementation` and
package versions before attributing a difference to the asset. Rebuild in a
separate output and keep both receipts. Clearing the digest alone can mislabel
code already loaded in memory.

### Recover a handoff by rebuilding

With a saved revision, [checkout](#continue-under-the-original-name) restores the edit base
without running earlier programs. For a loose file, start with the author copy from
[the history export below](#choose-the-handoff).
`source --program delivery/overlook-history --params` can show the right settings
and still say “no revision kept to edit from” (`source: null` in JSON). Read the
same folder with `--history` to find the source id the author sent. An id alone
cannot act as an edit base in a workspace that lacks that revision.

Review the program and inputs first. Copy them together into a fresh folder
under `programs/`, including any `remix-*.json` record. Rebuild by program path
into a separate output using the received parameters and merge mode. For the
blue bench above, use the commands for your shell.

**Windows · PowerShell 7**

```powershell
$sent = greenware source --program delivery/overlook-history --history --json | ConvertFrom-Json
if (!$sent.history) { throw "Missing handoff history" }
$rebuilt = greenware build --program programs/overlook/overlook.gw.py --params '{"width":1.8,"paint":"#20458b"}' --merge material --out retrieved --json | ConvertFrom-Json
if (!$rebuilt.source -or $rebuilt.source -cne $sent.history[-1].source) {
    throw "Source mismatch. Check the program, inputs, settings and merge mode."
}
$rebuilt.source
```

**macOS · zsh** and **Linux · bash**

```sh
sent="$(greenware source --program delivery/overlook-history --history --json | python -c 'import json, sys; h = json.load(sys.stdin).get("history") or []; assert h, "Missing handoff history"; print(h[-1]["source"])')"
rebuilt="$(greenware build --program programs/overlook/overlook.gw.py --params '{"width":1.8,"paint":"#20458b"}' --merge material --out retrieved --json | python -c 'import json, sys; print(json.load(sys.stdin).get("source") or "")')"
[ -n "$rebuilt" ] && [ "$rebuilt" = "$sent" ] || { echo "Source mismatch. Check the program, inputs, settings and merge mode." >&2; exit 1; }
echo "$rebuilt"
```

Use JSON to read the full id. Compare the rebuilt GLBs with the received meshes
before editing. Use the returned source id (`$rebuilt.source` or `"$rebuilt"`) as the base. Pass the settings you want to
keep on the edit, as omitted values return to the program defaults.

Reading the program or its history leaves an interrupted publication alone.
If `source` reports `BUNDLE_RECOVERY_REQUIRED`, run `measure` on the affected
folder, for example `greenware measure --bundle delivery/overlook-history`.
This lets the normal bundle reader restore the earlier version. Inspect it again.
Use `check` separately to verify the meshes and rebuild the reviewed program.

Open the generated program to make a lasting edit. Keep the adjacent `remix-*.json` record
with it. Compare the new revision's parent source with the original. Check that the credit
survives before you save it. If a file or earlier revision is missing, recover the original
matching copy from the collection. Use a new name for a new branch of the design.

For an asset with adjustable dimensions, try
`greenware build --program programs/overlook/overlook.gw.py --extremes 3`.
Each built row names its own bundle. Use that path with `measure --contacts --level 0`
and `picture --clay` to check fit at the ends of a range. The rows keep the remix credit.
If a single build misses a target, inspect `out/overlook.failed` the same way. The failed
copy stays out of the revision store and the previous good model stays in place.
Build the chosen values normally and review the result before delivery.

### Check every sampled width in one Python run

Run this in the same folder as the comparison command. It prints each build name,
level, triangle count and number of connected sets. For a bench, follow up on a
disconnected board. Other designs may have intentionally separate parts. One set
means the parts connect somewhere. Use specific gap checks to verify the intended
joins. Review the pictures as well. The automatic angle favours a changing outline
and can miss a detail that blends into the background.

```python
from pathlib import Path
import json
import greenware as gw

table = json.loads(Path("out/overlook.extremes/extremes.json").read_bytes())
print("All targets met", table["ok"], "Skipped by cap", table["not_built"])
for row in table["builds"]:
    if row.get("error"):
        print(row["build"], row["error"])
    if row["built"]:
        for level, triangles in enumerate(row["triangles"]):
            report = gw.measure(bundle=row["bundle"], level=level, contacts=True)
            print(row["build"], level, triangles, report.contacts["component_count"])
```

## Choose the handoff

| Who needs it? | Command | Contents |
|---|---|---|
| Another author | `greenware export --revision <revision> --out delivery/bench-author` | Editable copy of the selected revision |
| An author tracing changes | `greenware export --bundle out/overlook --out delivery/overlook-history --history` | Editable copy plus available required earlier sources |
| A game | `greenware export --bundle out/overlook --out delivery/overlook-game --runtime` | Runtime meshes, metadata, credit and lineage |
| A teammate needing a dated receipt | `greenware stamp --bundle out/overlook --out delivery/review --runtime` | `bundle/` and `stamp.json` with verified file hashes |

Exports write to fresh destinations. A game copy omits Python and editable part records.
For history export, keep the program and its build output inside the same initialized
workspace. A copy outside it may have only the ledger. History export needs all required
revisions locally. If you see `HISTORY_UNAVAILABLE`,
recover the original workspace, or omit `--history` to retain the ledger alone.
Creating a workspace after an edit cannot restore a lost version. Review the contents before sharing
anything, including credits and game-specific data.

## Continue under the original name

Keep the same name for a revision going back into a game. Use `remix` for a
separate model. The two paths start with the [same review](#open-a-copy-safely).

Use the saved bench above (`$saved.revision` in PowerShell, `"$rev"` in bash or zsh) and a
fresh workspace. If you received an author folder, use [save](#save-what-you-inspected) on
that folder first. For a full handoff, the sender needs to include `--history` when exporting.

**Windows · PowerShell 7**

```powershell
$collection = (Resolve-Path .greenware/collection).Path
greenware init --path ../bench-editor
Push-Location ../bench-editor
greenware checkout --revision $saved.revision --collection $collection
```

**macOS · zsh** and **Linux · bash**

```sh
collection="$PWD/.greenware/collection"
greenware init --path ../bench-editor
(
  set -eu
  cd ../bench-editor
  greenware checkout --revision "$rev" --collection "$collection"
)
```

The preview lists the inputs, imports, settings and edit base. Inspect the actual
files before copying. If the owner trusts the code and inputs to run locally,
the following example changes the cedar finish on the bench. The first command
copies the files. The edit runs the program.

**Windows · PowerShell 7**

```powershell
$copy = greenware checkout --revision $saved.revision --collection $collection --trust --json | ConvertFrom-Json
if (!$copy.copied) { throw "Could not create a working copy" }
$settings = $copy.params | ConvertTo-Json -Depth 100 -Compress
greenware edit --program $copy.program --base $copy.source --params $settings --merge $copy.merge --replacements '[{"old":"#bb6330","new":"#854836"}]'
greenware check --bundle out/bench
greenware export --bundle out/bench --out handoff/bench --history
Pop-Location
```

**macOS · zsh** and **Linux · bash**

```sh
(
  set -eu
  cd ../bench-editor
  copy_json="$(greenware checkout --revision "$rev" --collection "$collection" --trust --json)"
  prog="$(printf '%s' "$copy_json" | python -c 'import json, sys; d = json.load(sys.stdin); assert d.get("copied"), "Could not create a working copy"; print(d["program"])')"
  base="$(printf '%s' "$copy_json" | python -c 'import json, sys; print(json.load(sys.stdin)["source"])')"
  merge="$(printf '%s' "$copy_json" | python -c 'import json, sys; print(json.load(sys.stdin)["merge"])')"
  settings="$(printf '%s' "$copy_json" | python -c 'import json, sys; print(json.dumps(json.load(sys.stdin)["params"], separators=(",", ":")))')"
  greenware edit --program "$prog" --base "$base" --params "$settings" --merge "$merge" --replacements '[{"old":"#bb6330","new":"#854836"}]'
  greenware check --bundle out/bench
  greenware export --bundle out/bench --out handoff/bench --history
)
```

The working program has its original text and defaults. Pass the returned settings
to keep the selected values. The edit base records the branch, including the
reviewed credit and the earlier sources delivered with a scene's placed assets.
`missing_sources` lists earlier ids absent from the handoff. Their ledger entries
remain, but a fresh workspace needs the missing programs for a full history export.
If a name or an earlier branch conflicts with local work, use a fresh workspace.
The original saved revision stays untouched.

## Scenes

Use the scene folder as the bundle for `measure`, `save` and `export`. Inspect each placed asset
with `first_look` and review the layout program and its helpers separately. A scene remix
copies the layout and the asset inputs together. Keep placement keys stable for an existing
game. Use `check --bundle` on the new scene by itself. Compare placement keys
and each child's revision before and after changing just one building.
[Try it on Ridge Lake](terrain.md#keep-a-reviewed-hillside).

## From an agent client

The CLI and SDK can use collection operations directly. For MCP, start the server with
`greenware mcp --workspace . --collection` to advertise the collection operations.
Use the CLI or local SDK for `remix` and `checkout`. These can write executable code into a project. See the
[remix guide](../src/greenware/guide/skills/greenware-remix-asset/SKILL.md).
