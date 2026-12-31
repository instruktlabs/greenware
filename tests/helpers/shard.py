"""Run one even share of the suite, and record how long each test took.

    python -m pytest -p helpers.shard --shard 3/10 --times out/times-3.json

Every test is in exactly one share. Shares are balanced with the seconds in tests/test_times.json, which lists the
slow tests only: a test it does not name counts as a quick one, so a new test needs no entry. Neighbours in a file
stay together where they can, since they often share a module's fixture.

To refresh the seconds, download a CI run's times and give this file the folder:

    gh run download RUN --pattern "times-windows*" --dir out/times
    python tests/helpers/shard.py out/times"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

TIMES = Path(__file__).resolve().parents[1] / "test_times.json"
NEEDS_GPU = TIMES.with_name("needs_gpu.txt")
PIECES = 6  # a share is filled from about this many runs of neighbouring tests


def shares(names: list[str], count: int, times: dict[str, float], quick: float) -> list[list[int]]:
    """The positions in `names` that each of `count` shares runs. The same on every machine and worker."""
    cost = [times.get(name, quick) for name in names]
    most = sum(cost) / count / PIECES
    runs: list[tuple[float, list[int]]] = []
    for i, name in enumerate(names):
        file = name.split("::")[0]
        if runs and names[runs[-1][1][-1]].split("::")[0] == file and runs[-1][0] + cost[i] <= most:
            runs[-1] = (runs[-1][0] + cost[i], [*runs[-1][1], i])
        else:
            runs.append((cost[i], [i]))
    filled: list[tuple[float, int, list[int]]] = [(0.0, k, []) for k in range(count)]
    for seconds, places in sorted(runs, key=lambda run: (-run[0], run[1][0])):
        filled.sort()
        total, k, held = filled[0]
        filled[0] = (total + seconds, k, held + places)
    return [sorted(held) for _, _, held in sorted(filled, key=lambda share: share[1])]


def needs_gpu() -> list[str]:
    return [line for line in NEEDS_GPU.read_text(encoding="utf-8").splitlines() if line and line[0] != "#"]


def without_gpu(names: list[str], listed: list[str]) -> list[int]:
    """The positions in `names` left once the listed tests are out. A listed name that is not there is an error, so
    the list cannot go stale unseen."""
    if gone := sorted(set(listed) - set(names)):
        raise pytest.UsageError(f"{NEEDS_GPU.name} names tests that were not collected: {', '.join(gone)}")
    out = set(listed)
    return [i for i, name in enumerate(names) if name not in out]


def pytest_addoption(parser):
    parser.addoption("--without-gpu", action="store_true",
                     help=f"leave out the tests {NEEDS_GPU.name} lists, which need a real graphics card")
    parser.addoption("--shard", help="run share K of N, given as K/N with K from 1")
    parser.addoption("--times", help="write each test's seconds and outcome to this JSON file")


def pytest_report_header(config):
    if config.getoption("--without-gpu"):
        return f"left out of the whole suite: {len(needs_gpu())} tests that need a real graphics card ({NEEDS_GPU.name})"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if config.getoption("--without-gpu"):
        keep = without_gpu([item.nodeid for item in items], needs_gpu())
        config.hook.pytest_deselected(items=[item for i, item in enumerate(items) if i not in set(keep)])
        items[:] = [items[i] for i in keep]
    asked = config.getoption("--shard")
    if not asked:
        return
    k, _, n = asked.partition("/")
    if not (k.isdigit() and n.isdigit() and 1 <= int(k) <= int(n)):
        raise pytest.UsageError(f"--shard needs K/N with K from 1 to N, got {asked!r}")
    known = json.loads(TIMES.read_text(encoding="utf-8")) if TIMES.is_file() else {"quick_s": 1.0, "slow": {}}
    mine = set(shares([item.nodeid for item in items], int(n), known["slow"], known["quick_s"])[int(k) - 1])
    config.hook.pytest_deselected(items=[item for i, item in enumerate(items) if i not in mine])
    items[:] = [item for i, item in enumerate(items) if i in mine]


def pytest_configure(config):
    if config.getoption("--times") and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_Record(Path(config.getoption("--times"))), "greenware-times")


class _Record:
    def __init__(self, path: Path):
        self.path, self.rows = path, {}

    def pytest_runtest_logreport(self, report):
        row = self.rows.setdefault(report.nodeid, {"s": 0.0, "outcome": "passed"})
        row["s"] = round(row["s"] + report.duration, 3)
        if report.outcome != "passed":
            row["outcome"] = report.outcome

    def pytest_sessionfinish(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.rows, indent=0, sort_keys=True), encoding="utf-8")


SLOW_S = 2.0  # tests/test_times.json names a test that takes at least this long


def recorded(rows: dict[str, float]) -> dict:
    """What tests/test_times.json holds for these seconds by test."""
    slow = {name: round(s, 1) for name, s in sorted(rows.items()) if s >= SLOW_S}
    quick = [s for s in rows.values() if s < SLOW_S]
    return {"quick_s": round(sum(quick) / max(1, len(quick)), 2), "slow": slow}


if __name__ == "__main__":
    import sys

    found = {}
    for file in sorted(Path(sys.argv[1]).rglob("*.json")):
        found.update({name: row["s"] for name, row in json.loads(file.read_text(encoding="utf-8")).items()})
    TIMES.write_text(json.dumps(recorded(found), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(found)} tests, {len(recorded(found)['slow'])} of them slow, written to {TIMES}")
