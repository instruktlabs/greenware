# Install Greenware locally

Choose a **wheel** to make models in a new project or a **[checkout](#work-from-a-clone)** to develop Greenware. Both give you the Python SDK, the `greenware` command, an MCP server, agent skills and local importer helpers. Use standard CPython 3.11 or later. The examples below use 3.13. Drawing previews needs a working WebGPU graphics adapter and driver.

**Blender is optional.** The wheel carries Python helper files. Running `greenware importers` creates an add-on ZIP without starting Blender. Install Blender only for its own import checks and saved scene updates, or to work with the asset there. A fresh workspace has no external readers. Use `greenware picture --bundle out/bench` for a native preview. To check a browser import, install the three.js extra and use `greenware matrix --bundle out/bench --engines three`. Save a choice with `greenware targets --use three`.

## Install one wheel

After [activating a virtual environment](#create-a-virtual-environment), run `python -m pip install greenware` and [check the installation](#check-the-installation). On macOS, pip selects the portable wheel. The Intel Mac and macOS editor checks are still pending.

For a local install, keep the wheel in a folder called `wheels` beside your project. Use the actual filename if your build has a different version. Give pip a file path so a new workspace can record which package you installed.

| Filename ends in | Use it for |
| --- | --- |
| `py3-none-any.whl` | Python implementations on platforms supported by the runtime dependencies |
| `cp311-abi3-win_amd64.whl` | Native acceleration on x86-64 Windows with standard CPython 3.11 or later |
| A compatible `cp311-abi3` Linux tag | Native acceleration on the Linux architecture and runtime named by the tag |

### Create a virtual environment

Choose the commands for your operating system. Use the same environment for the install and checks below. If you use the [checkout](#work-from-a-clone), uv creates the environment for you. Without a system Python 3.13, run `uv venv --seed --python 3.13 .venv` instead of the first line on any system.

**Windows · PowerShell 7**

```powershell
py -3.13 -m venv .venv
. ./.venv/Scripts/Activate.ps1
```

**macOS · zsh**

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

**Linux · bash**

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

### Install on Windows, macOS or Linux

The portable wheel uses the same commands on all three platforms. Install it first to check the Python dependencies and graphics driver. See [platform verification](native-wheel.md#platform-verification) for current test coverage.

```sh
python -m pip install ./wheels/greenware-0.1.7-py3-none-any.whl
```

For a native install, use the wheel whose tag matches your system in the fresh environment instead. On x86-64 Windows that is

```sh
python -m pip install ./wheels/greenware-0.1.7-cp311-abi3-win_amd64.whl
```

On Linux, use the `cp311-abi3-manylinux_…` wheel built for your architecture. On Apple silicon, use the portable wheel or [build the accelerator locally](native-wheel.md#build-and-install). See [platform verification](native-wheel.md#platform-verification) for tested versions.

Both wheels use the same package name and version. Pip can skip a switch from one to the other as “already installed”. Use separate environments for a comparison, or [switch an existing install](#switch-an-existing-install). Set `GREENWARE_NATIVE=0` for one process to test the Python algorithms in a native install.

Pip normally resolves dependencies from its configured sources. For an **offline install**, put all required dependency wheels for your Python version and platform in `dependencies`. Use a fresh environment and disable indexes.

```sh
python -m pip install --no-index --find-links ./dependencies ./wheels/greenware-0.1.7-py3-none-any.whl
```

The [wheel builder](native-wheel.md#build-and-install) produces Greenware's own packages. You supply the dependency folder. A bare package name with `--find-links` can lose the path needed by `greenware init`.

## Check the installation

```sh
python -m pip check
greenware discover --capabilities
```

Check the Python version and the `native` line. The portable wheel reports `Python (compiled module unavailable)`. A compatible native wheel normally reports `compiled` and lists six accelerated functions for winding, triangulation, overlap candidates, cover counts and mesh optimization. Run `greenware discover --capabilities --json` for the package lists and the `native.active` flag. Read the [native guide](native-wheel.md) to compare builds or investigate a missing accelerator.

If your shell cannot find the command, try `python -m greenware discover --capabilities` in the activated environment. The following command shows the exact interpreter and imported module. Check these paths if an old checkout or a different virtual environment appears to be active.

```sh
python -c "import sys, greenware; print(sys.executable, greenware.__file__)"
```

Greenware installs `opencv-python-headless` to compare pictures. It shares the `cv2` module with `opencv-python` and the `opencv-contrib` packages, and they overwrite each other when installed together. `greenware doctor` reports this. [Licensing](../LICENSING.md#packages-installed-with-greenware) lists the terms of the libraries that come with it. Follow [the repair steps](vision.md#if-opencv-does-not-load), or keep Greenware in an environment of its own.

## Switch an existing install

For a **matching pair** from the same build with identical dependencies, you can replace just the portable package. Close running Greenware processes first. In the environment where the portable wheel already passes `pip check`, install the native wheel matching your system (for example `cp311-abi3-win_amd64.whl` on x86-64 Windows or your architecture’s `cp311-abi3-manylinux_…` wheel on Linux):

```sh
# Replace the filename with the native wheel for your system (for example cp311-abi3-manylinux_… on Linux)
python -m pip install --no-index --force-reinstall --no-deps ./wheels/greenware-0.1.7-cp311-abi3-win_amd64.whl
python -m pip check
greenware discover --capabilities
```

Check that native functions are active. For a different release or changed dependencies, use the normal install route in a new environment. The [upgrade notes](upgrading.md) say what a newer release changes in your assets.

An existing workspace can still refer to the previous wheel. From its parent folder, run `greenware workspace --path my-models`. If it reports an outdated `pyproject.toml`, review the other proposed updates, then run

```sh
greenware workspace --path my-models --action upgrade
greenware workspace --path my-models
```

Upgrade refreshes unchanged templates. If the report lists an edited file under **Kept**, check the Greenware path in `[tool.uv.sources]` yourself and retain your custom dependencies. Restart the agent client so it loads the new package.

## Add only what your task needs

Specify extras on the wheel path as part of the original installation, for example `python -m pip install "./wheels/greenware-0.1.7-py3-none-any.whl[three,unwrap]"`.

| Task | Python extra | Other requirements |
| --- | --- | --- |
| Model, measure, draw and export a basic asset | Base package | Graphics driver for previews |
| Compare saved pictures | Base package | None |
| Run the three.js comparison | `three` for Playwright | Installed Chrome. A game using the helper supplies its own compatible `three` package. |
| Build exact solids | `solids` for Open Cascade | A matching binary dependency for your interpreter |
| Solve automatic skin weights | `skin` for libigl | Explicit mesh weights can be authored with the base package. |
| Unwrap charts automatically | `unwrap` for xatlas | Explicit mesh UVs can be authored with the base package. |
| Use SciPy or trimesh in an author program | `runner` | Check each program's imports before building. |

Put Node on `PATH` for meshoptimizer ordering, simplification and mesh compression. The optimizer archive is packaged with Greenware. A wheel user can skip npm for these operations. For a standalone viewer export, see [runtime optimization](runtime-optimization.md) and `python -m greenware.optimize --help`.

## Start a project and connect an agent

Choose an unused folder. From its parent, run

```sh
greenware init --path my-models --harness codex
greenware workspace --path my-models
cd my-models
greenware discover --capabilities
```

Confirm that the workspace root is `my-models`. Keep editable Python under `programs/`, builds under `out/` and local history under `.greenware/`. Try the [bench exercise](../README.md#build-a-bench) from here.

Use `greenware init --help` for other clients. Without a client, omit `--harness` and request `--skills` to write the guides. Use `--targets three godot` on `init` to configure import checks for those readers. You still install the editor and any extras in the environment running the tool. For example, selecting `three` adds the Playwright extra to the new project's dependency list. The generated MCP launcher uses the Python that ran `init`.

To run the server directly, use `greenware mcp --workspace my-models` from the **parent** directory. Tool listings follow the workspace targets. Use `--everything` for the full authoring list or `--collection` for the separate collection tools and guide. If a helper is absent from a small client list, try the corresponding CLI command.

The workspace's `pyproject.toml` records the original wheel or editable checkout under `[tool.uv.sources]`. Keep that source available. Run `uv lock` where dependency metadata is available before relying on uv's offline cache. A working pip environment alone cannot populate uv's metadata cache. After moving the project, [inspect and repair its launcher](workspaces.md#after-a-move-or-an-upgrade).

## Get the engine helpers

Run this command from the workspace. It prints the paths to the Blender add-on, Godot add-on, Unity package, Unreal Python package and skin probe source, three.js package and Roblox Studio helpers.

```sh
greenware importers --all-helpers --out out/importers --json
```

Omit `--all-helpers` to get only the Blender add-on and Unreal Python package. Keep any edited project copies when you upgrade. Use a new output directory and compare the changes. Follow [the engine guide](engines.md#copy-the-project-helpers) for the install location and separate editor requirements of each target. [Static s&box export](sbox.md) uses a separate `--sbox` invocation.

## Work from a clone

You need a trusted checkout, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node with npm. If `uv --version` fails, install uv with its official installer and open a new terminal.

| System | Install uv |
| --- | --- |
| Windows · PowerShell 7 | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| macOS · zsh | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Linux · bash | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

From the checkout root, install the locked development dependencies and JavaScript tools. `uv sync` creates an editable Python environment and fetches Python 3.13 if it is missing. `npm ci` prepares three.js and the glTF validator.

**Windows · PowerShell 7**

```powershell
uv sync --locked --python 3.13 --all-extras --all-groups
npm ci --ignore-scripts
. ./.venv/Scripts/Activate.ps1
greenware discover --capabilities
```

**macOS · zsh** and **Linux · bash**

```sh
uv sync --locked --python 3.13 --all-extras --all-groups
npm ci --ignore-scripts
source .venv/bin/activate
greenware discover --capabilities
```

To use the environment you just synced without activating it, prefix Greenware commands with `uv run --no-sync` from the checkout. The editable installation uses Python by default. Building the [optional native wheel](native-wheel.md) requires a separate Rust toolchain.

The lock file lists prebuilt packages for x86-64 Windows, Apple Silicon macOS, and x86-64 and ARM64 Linux, with three gaps. The locked `opencv-python-headless` has prebuilt packages for macOS 15 and later only. An install without the lock file picks an older OpenCV that supports macOS 13 on Apple Silicon and macOS 14 on Intel. On an Intel Mac, the locked `cryptography` has no prebuilt package, so uv builds it from source, which needs Rust and OpenSSL. On ARM64 Linux, the optional `xatlas` builds from source, which needs a C++ compiler. The Intel Mac and ARM64 Linux configurations remain unverified.

**Apple silicon.** The native wheel passed checks on CPython 3.11, 3.12 and 3.13. The prebuilt xatlas wheel can produce different seams from x86-64 Windows and Linux. A [controlled xatlas source build](uv-portability.md) reproduced the reference charts in the UV regression check. Use that setup when a project needs the same automatic unwrap on each machine. The base package needs no xatlas compiler. Mac editor imports still need verification.

### Run checks through the drawing queue

Pictures, engines and tests that draw take turns through one lock per user. Run a focused test file with `--shared`. Engine, matrix and native wheel checks run alone, so omit `--shared` for them.

**Windows · PowerShell 7**

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py scripts/one_at_a_time.py --shared $py -m pytest -q tests/test_example_library.py
```

**macOS · zsh** and **Linux · bash**

```sh
py="$PWD/.venv/bin/python"
"$py" scripts/one_at_a_time.py --shared "$py" -m pytest -q tests/test_example_library.py
```

Maintainers run the full integration script, `scripts/check.ps1`, on Windows with PowerShell 7 once per reviewed batch. The focused commands above use Python on all three platforms.

## Editors on each system

The first three columns describe editor availability. The last column lists where Greenware has recorded an import. A working Python install alone does not verify the editor integration.

| Target | Windows | macOS | Linux | Greenware import verified on |
| --- | --- | --- | --- | --- |
| three.js in Chrome or Chromium | Yes | Yes | Yes | Windows, Linux |
| [Godot](https://docs.godotengine.org/en/stable/about/system_requirements.html) | Yes | Yes | Yes | Windows, Linux |
| [Blender](https://www.blender.org/download/requirements/) | Yes | Yes, current releases need Apple Silicon | Yes | Windows, Linux |
| [Unity](https://docs.unity3d.com/Manual/system-requirements.html) | Yes | Yes | Yes, on the Ubuntu releases Unity lists | Windows, Linux |
| [Unreal](https://dev.epicgames.com/documentation/unreal-engine/hardware-and-software-specifications-for-unreal-engine) | Yes | Yes | Yes, from Epic’s Linux download or a source build | Windows |
| [Roblox Studio](https://create.roblox.com/docs/studio/setup) | Yes | Yes | **No** | Windows |
| [s&box](https://store.steampowered.com/app/590830) editor | Yes | **No** | Steam lists Linux for s&box, but Greenware’s editor check currently requires Windows. | Windows |

**macOS is pending for every target.** Greenware searches the usual Mac install locations below, but no import has been recorded on a Mac. The `greenware importers --sbox` export writes plain source files on Windows, macOS and Linux and needs no editor. Its [compiled-model check](sbox-editor.md) (`scripts/sbox/editor.py`) currently requires Windows and refuses non-Windows hosts.

## Point Greenware at your editors

Greenware reads each editor’s program path from an environment variable, or from `engines.local.json` in the folder you run from or the workspace root. A set variable wins over the file. Inside a workspace with neither, Greenware also looks in the usual install locations and on `PATH`. Run `greenware discover --capabilities` to see which engines it found.

| Target | Variable | Key in `engines.local.json` |
| --- | --- | --- |
| three.js | `GREENWARE_CHROME` | `chrome` |
| Godot | `GREENWARE_GODOT` | `godot` |
| Blender | `GREENWARE_BLENDER` | `blender` |
| Unity | `GREENWARE_UNITY` | `unity` |
| Unreal | `GREENWARE_UNREAL` | `unreal` |
| Roblox Studio | `GREENWARE_ROBLOX` | `roblox` |

Write forward slashes in JSON on every system. Omit the editors you don’t have. Replace `<version>` with the folder name of your installation. A path starting with `~/` in the file means your home folder.

**Windows**

```json
{
  "chrome": "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "godot": "C:/Program Files/Godot/Godot.exe",
  "blender": "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe",
  "unity": "C:/Program Files/Unity/Hub/Editor/<version>/Editor/Unity.exe",
  "unreal": "C:/Program Files/Epic Games/UE_<version>/Engine/Binaries/Win64/UnrealEditor-Cmd.exe"
}
```

Greenware finds Roblox Studio on Windows from its installation record, so it rarely needs an entry.

**macOS.** Point to the program inside each `.app` bundle, not to the bundle itself.

```json
{
  "chrome": "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "godot": "/Applications/Godot.app/Contents/MacOS/Godot",
  "blender": "/Applications/Blender.app/Contents/MacOS/Blender",
  "unity": "/Applications/Unity/Hub/Editor/<version>/Unity.app/Contents/MacOS/Unity",
  "unreal": "/Users/Shared/Epic Games/UE_<version>/Engine/Binaries/Mac/UnrealEditor-Cmd",
  "roblox": "/Applications/RobloxStudio.app/Contents/MacOS/RobloxStudio"
}
```

**Linux.** Use `command -v google-chrome-stable godot blender` to find programs on your `PATH`.

```json
{
  "chrome": "/usr/bin/google-chrome-stable",
  "godot": "/usr/bin/godot",
  "blender": "/opt/blender-<version>/blender",
  "unity": "~/Unity/Hub/Editor/<version>/Editor/Unity",
  "unreal": "/opt/UnrealEngine/Engine/Binaries/Linux/UnrealEditor"
}
```

Roblox Studio is omitted on Linux because it runs only on Windows and macOS.

To set a variable for the current shell instead, use the line for your system.

| System | Example |
| --- | --- |
| Windows · PowerShell 7 | `$env:GREENWARE_GODOT = "C:/Program Files/Godot/Godot.exe"` |
| macOS · zsh | `export GREENWARE_GODOT="/Applications/Godot.app/Contents/MacOS/Godot"` |
| Linux · bash | `export GREENWARE_GODOT="$(command -v godot)"` |

Add the same line to your PowerShell profile, `~/.zshrc` or `~/.bashrc` to keep it. The [engine guide](engines.md) covers what each reader needs and what the comparison proves.
