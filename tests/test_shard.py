"""Each share of the suite is even, and together they leave nothing out (helpers/shard.py)."""
import json

import pytest

from helpers.shard import TIMES, needs_gpu, recorded, shares, without_gpu

NAMES = [f"tests/test_{f}.py::test_{i}" for f in "abcde" for i in range(40)]


@pytest.mark.parametrize("count", [1, 3, 10, 250])
def test_every_test_is_in_exactly_one_share(count):
    slow = {NAMES[3]: 90.0, NAMES[77]: 40.0}
    held = shares(NAMES, count, slow, 0.5)
    assert len(held) == count
    assert sorted(i for share in held for i in share) == list(range(len(NAMES)))
    assert held == shares(NAMES, count, slow, 0.5)


def test_slow_tests_are_spread_out():
    slow = {NAMES[i]: 30.0 for i in range(8)}
    held = shares(NAMES, 4, slow, 0.1)
    cost = [sum(slow.get(NAMES[i], 0.1) for i in share) for share in held]
    assert max(cost) < 1.1 * min(cost)


def test_the_recorded_times_are_seconds_by_test():
    known = json.loads(TIMES.read_text(encoding="utf-8"))
    assert known["quick_s"] > 0 and all(s > known["quick_s"] for s in known["slow"].values())
    assert recorded({"a": 0.2, "b": 0.4, "c": 9.04}) == {"quick_s": 0.3, "slow": {"c": 9.0}}


def test_only_the_listed_tests_are_left_out_and_a_stale_name_is_refused():
    assert [NAMES[i] for i in without_gpu(NAMES, NAMES[2:4])] == NAMES[:2] + NAMES[4:]
    with pytest.raises(pytest.UsageError, match="test_gone"):
        without_gpu(NAMES, [NAMES[0], "tests/test_a.py::test_gone"])
    assert len(needs_gpu()) == len(set(needs_gpu())) > 0
