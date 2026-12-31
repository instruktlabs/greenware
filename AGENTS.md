# Working on Greenware with a coding agent

This guide is for agents that change this repository. To make models with Greenware, start with the
[README](README.md) or run `greenware init` in your own project, which writes a guide for that.

[Contributing](CONTRIBUTING.md) covers setup, checks and what a good pull request includes. [The design](docs/spec.md)
says what Greenware should do. The points below are the ones agents miss most often.

## Where things are

- `src/greenware/`: the package. The SDK, the command line and MCP all call `ops/`, so a change to one reaches all three.
- `importers/`: one folder per engine. Each has its own README.
- `src/greenware/guide/catalog.py`: the descriptions that agents read. Change it when an author would see a difference.
- `tests/`: one file per behaviour. Tests that need an engine carry the `engine` marker and one for the engine.

## Check your work

- Run the test file for what you changed through `scripts/one_at_a_time.py --shared`. Pull requests run the whole
  suite in parallel shares, without the engine tests and the few that need a real graphics card.
- After editing `importers/`, run `scripts/pack_engine_resources.py` and `scripts/package_importers.py --check`. After
  editing `examples/`, run `scripts/pack_examples.py`. The package holds packed copies of both.
- Look at every picture you make before you call the work done.
- Say what you ran and what you could not. A test you skipped is not a pass.

## Rules

- **Never weaken, skip or delete a test to make it pass.** Ask a maintainer instead.
- **A pinned fingerprint changes only when a maintainer has agreed.** Every author's saved assets depend on them. The
  same program must give the same fingerprint on every system.
- **A test must pass when it runs alone.** Shares run in any order.
- **Errors name the place and the next step.** Follow the ones already there.
- **Protect saved work.** An importer update keeps what the game's author changed, or refuses and leaves the scene as
  it was.
- **Keep private things out:** no customer or game names, personal paths, credentials, or art you may not share.
- Ask before you merge, release, or post on an issue.
