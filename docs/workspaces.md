# Set up, move or repair a workspace

A workspace is a project folder. Install Greenware with `python -m pip install greenware` in your active environment.
Keep the editable programs, finished bundles and `.greenware` folder together.

## Start with a new project

Choose one setup. For CLI or Python SDK work with local guides and no MCP launcher, run
`greenware init --path my-models --skills`. For MCP, choose your client instead.
Both setups support CLI and SDK calls. If the folder already has MCP settings,
you can leave them in place and use the CLI directly. Keep the existing folder.

```sh
greenware init --path my-models --harness codex --targets three godot
greenware workspace --path my-models --probe
greenware discover --capabilities --path my-models
cd my-models
```

Confirm that the reported root is your new folder. Author in `programs/`, inspect
bundles under `out/` and retain the history under `.greenware/`. A new `init`
refuses to overwrite a workspace.

## Before an unattended run

Run both checks above inside the actual client environment. The CLI can inspect the named
workspace from its parent. MCP always answers for the root its server was given. Confirm the
root and installed version in the reply. Require a successful tool call and a fresh output
artifact before counting a job as complete. An agent process can exit successfully after
its shell failed to start.

Discovery prints text by default. For a script, request JSON and read the nested fields.

```powershell
$reply = greenware discover --capabilities --path my-models --json | ConvertFrom-Json
$reply.capabilities.workspace.root
$reply.capabilities.greenware
```

In Python, SDK calls return objects with named fields. For example, a custom
camera result exposes `result.cameras` and `result.sheet_size`. Use
`model_dump(mode="json")` when a script needs a dictionary.

```python
import greenware as gw

print(gw.picture.result_fields())  # field names and types, without rendering
print(gw.build.result_fields()["BuildResult"]["parts"])  # int, already a count
result = gw.discover(capabilities=True)
print(result.capabilities["greenware"])
data = result.model_dump(mode="json")
print(data["capabilities"]["workspace"]["root"])
```

`workspace --probe` tests the owner's local build record and lock. It can create the private
state directory and a temporary file. It grants no permission to execute programs.
If the sandbox cannot write to the owner's home directory, the operator may supply
`GREENWARE_BUILT_LIST` as an absolute filename in a private, writable directory outside
all project folders. Set it in the launching process before starting the client and reuse it
for subsequent checks by the same owner. Never use a path supplied by received content,
a shared folder or a project-controlled file. Keep the directory out of project exports.
A client that strips the setting or blocks writes should report the failed probe.
Keep [source review](program-trust.md) enabled.

### Structured arguments on Windows, macOS and Linux

Save JSON as UTF-8 under the working directory. Quote the entire file argument in
PowerShell, bash or zsh, including the leading `@`. For example, save
`[{"eye":[1,-2,1],"target":[0,0,0]}]` as `camera views.json`, then run

```sh
greenware picture --bundle out/model --views '@camera views.json'
```

The CLI accepts these files on JSON options such as `--views`, `--params` and
`--replacements`. Each file must be a JSON object or array up to 1 MiB. UTF-8
with or without a byte order mark and either common line ending work. Use native
lists and dictionaries in the SDK and MCP. For example, in a Python script:

```python
from pathlib import Path
import greenware as gw

path = Path("programs/model.gw.py")
text = path.read_text(encoding="utf-8")
bundle = gw.source(program="out/model", params=True)
print(bundle.source)
```

When editing an existing delivery, start with its bundle's source ID. A study built elsewhere
can use the same Python with different parameter values. The working program still reports
the newest matching study. Check its `edit_note` before choosing a base.

### Updating a scene component

Change the component first. Rebuild the unchanged scene into the same output with
the same parameter values and types. For a verified local delivery, Greenware
continues the delivered history even when a study already used the new component.
Check `greenware source --program out/model --history` and use the new ID to edit
placements. Editing the scene text and its components by hand at the same time
can start a different history. Keep experiments in a separate output. Do not rely
on automatic continuation for received, remixed or damaged bundles.

## After a move or an upgrade

Run the following from the moved workspace using a trusted local installation of
Greenware. If you moved a virtual environment, set that environment aside and recreate
it after checking the source path. The first command only inspects the setup.

```sh
greenware workspace
greenware workspace --action repair
greenware workspace --action upgrade
```

Choose the action you need. Repair restores missing setup files. Upgrade also
refreshes files that still match their recorded templates and updates the setup
record. It can fix the path in a generated launcher after a move. Neither command
installs dependencies, runs your asset programs or adds a native execution grant.

- **Missing** lists files the setup can restore.
- **Outdated** lists generated files that an upgrade can refresh.
- **Kept** lists files the owner controls. Compare these with a fresh sample if you
  want to adopt parts of a newer guide.
- **Issues** names settings that need manual attention. Check the command's exit code.
  A nonzero result can mean some repairs succeeded while other issues remain.

An older project can lack a setup record. Upgrade adopts matching templates, keeps
unrecognized edits and records its decisions. If several clients have configuration
files, add `--harness` with the original client name. To change settings deliberately,
use `greenware targets --use three godot` for the targets or edit the client entry
as described below. Recheck after updating. Review any received programs again in
the new location using the [trust guide](program-trust.md).

## Source paths

After a PyPI install, `greenware init` pins your installed Greenware version in
`pyproject.toml`. No local wheel or checkout is needed. Run `greenware workspace`
inside the project to inspect its setup. After updating Greenware, review the report
before using `greenware workspace --action upgrade` to refresh managed files.

If you installed a local wheel or checkout, the path appears under `[tool.uv.sources]`.
Paths on the same drive are relative so the two folders can travel together.
Paths across drives on Windows are absolute.

For a checkout, retain the editable setting.

```toml
[tool.uv.sources]
greenware = { path = "../greenware", editable = true }
```

For a wheel, use its actual local filename and omit `editable`. Check the source
before running `uv sync` in the workspace. Keep the original file or checkout available.

The workspace can use a separate Python environment. Include the extras the model
and importer need in the existing `[project]` section. For example, a skinned
character going to three.js needs the weight solver and the browser driver.

```toml
dependencies = ["greenware[skin,three]"]
```

An explicit `--targets three` includes the driver in a new project. Omitting
`--targets` keeps the base dependency even though the default matrix includes
three.js. Choosing targets later leaves the project file untouched. Use
`greenware workspace --action upgrade` to refresh an unchanged template. For an
edited dependency list, add the extra yourself and keep the other entries.
Run `uv sync` and then `uv run greenware discover --capabilities` here. The
browser driver still needs an installed browser. Check which Python the agent
launcher uses, since it can point to the original installation.

## Client settings

A launcher names an absolute Python path and a workspace path. When Greenware keeps
an edited launcher, generate a sample in an unused folder and compare only its
Greenware entry. For example, to get a Claude Code configuration, run

```sh
greenware init --path greenware-guide-example --harness claude-code
```

Keep the owner's other servers and settings. Set the path after `--workspace` to the
real workspace and use the Python with Greenware installed. If the agent guide
includes a fallback command, update that path too.

| Harness | Config containing the Greenware server entry |
|---|---|
| Claude Code | `.mcp.json` |
| Codex | `.codex/config.toml` |
| Cursor | `.cursor/mcp.json` |
| OpenCode | `opencode.json` |
| Copilot | `.vscode/mcp.json` |
| Antigravity | `.agents/mcp_config.json` |

Use the names `claude-code`, `codex`, `cursor`, `opencode`, `copilot` and `antigravity`
with `--harness`. OpenCode 2 entries use `mcp.servers.greenware` with `protocol` set
to `legacy` and `codemode` set to false to expose individual tools. An upgrade replaces
a recognized stock OpenCode 1 entry. Compare a customized configuration with a new sample
before migrating the Greenware block by hand.

The server also offers the skills itself, through MCP's
[Skills extension](https://modelcontextprotocol.io/extensions/skills/overview). A client that supports the
extension lists them without any files in the project. Other clients can read the same files as resources,
such as `greenware://skills/greenware-author-asset/SKILL.md`. In a project where `init` wrote the skills
too, a client may show both copies.

Restart the harness and call MCP `discover` with `capabilities` set to true. Check that the answer
reports the new workspace root. If a client loses a tool or picture, try the
[local client comparison](harnesses.md).

## Deliver a dated copy

Use `stamp` when a teammate or a game needs an identifiable result of a session.
Choose a new destination for each delivery. Both forms check the complete original.
No existing output folder is replaced.

```sh
greenware stamp --bundle out/bench --out handoff/bench-author
greenware stamp --bundle out/bench --out handoff/bench-game --runtime
```

Point the importer at the new `bundle/` folder. Its sibling `stamp.json` records
UTC time, the Greenware version and implementation making the copy, original
builders from available recipes, the fingerprint, generation and SHA-256 of each
file. The game form omits programs and parts records. Use the author form when
someone will revise the asset. A full scene carries its placed assets as well.

The same functions are available to local Python scripts.

```python
from greenware.workspace import maintain, stamp

status = maintain(path=".")
if status.ok:
    result = stamp(bundle="out/bench", out="handoff/bench-review")
    print(result.receipt)
```
