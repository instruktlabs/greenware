"""The drawing lock (scripts/one_at_a_time.py): a job runs alone, or shares the machine with up to three small ones.

A feature's own test files run side by side; the whole suite and the engines run alone.
"""
import importlib.util
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "one_at_a_time.py"


@pytest.fixture()
def lock(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("one_at_a_time_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "POLL_S", 0.02)
    return module, tmp_path / "drawing.lock"


def _later(call):
    """Start a call that may wait; returns its thread and where its answer lands."""
    got = []
    thread = threading.Thread(target=lambda: got.append(call()), daemon=True)
    thread.start()
    return thread, got


def _asked(module, path, jobs):
    """Wait until this many jobs stand in the queue. On a busy machine a thread can take a while to start."""
    until = time.monotonic() + 5
    while len(list(module.queue_path(path).glob("*"))) < jobs:
        assert time.monotonic() < until, "the waiting job has not taken its place in the queue"
        time.sleep(0.01)


def test_four_shared_jobs_run_side_by_side_and_a_fifth_waits_for_a_place(lock):
    module, path = lock
    held = [module.take_shared(path) for _ in range(module.PLACES)]
    assert len({place for place, _ in held}) == module.PLACES and all(waited == 0 for _, waited in held)
    thread, got = _later(lambda: module.take_shared(path))
    time.sleep(0.3)
    assert not got, "a fifth shared job ran beside four"
    module._free(held[0][0])
    thread.join(5)
    assert got and got[0][0] == held[0][0] and got[0][1] > 0


def test_a_job_that_runs_alone_waits_for_the_shared_ones_and_keeps_new_ones_out(lock):
    module, path = lock
    place, _ = module.take_shared(path)
    alone, got_alone = _later(lambda: module.take(path))
    _asked(module, path, 1)
    time.sleep(0.3)
    assert not got_alone, "a job ran alone beside a shared one"
    assert any(module.queue_path(path).iterdir()), "the waiting job has not taken its place in the queue"
    shared, got_shared = _later(lambda: module.take_shared(path))
    time.sleep(0.3)
    assert not got_shared, "a new shared job got in ahead of the job waiting to run alone"
    module._free(place)
    alone.join(5)
    assert got_alone and got_alone[0][0] == path
    time.sleep(0.3)
    assert not got_shared, "a shared job ran beside a job that runs alone"
    module._free(path)
    shared.join(5)
    assert got_shared and got_shared[0][0].parent == module.places_path(path)


def test_two_jobs_that_run_alone_take_turns(lock):
    module, path = lock
    first, _ = module.take(path)
    second, got = _later(lambda: module.take(path))
    time.sleep(0.3)
    assert not got
    module._free(first)
    second.join(5)
    assert got and got[0][1] > 0


def test_a_shared_job_that_asked_first_goes_before_a_later_job_that_runs_alone(lock):
    """Jobs that run alone, one after another, must not keep a waiting shared job out for ever."""
    module, path = lock
    first, _ = module.take(path)
    shared, got_shared = _later(lambda: module.take_shared(path))
    _asked(module, path, 1)
    time.sleep(0.2)
    alone, got_alone = _later(lambda: module.take(path))
    _asked(module, path, 2)
    time.sleep(0.3)
    assert not got_shared and not got_alone
    module._free(first)
    shared.join(5)
    assert got_shared, "the shared job that asked first was passed over"
    time.sleep(0.3)
    assert not got_alone, "a job ran alone beside the shared one"
    module._free(got_shared[0][0])
    alone.join(5)
    assert got_alone and got_alone[0][0] == path
    assert not any(module.queue_path(path).iterdir()), "a ticket was left behind"


def test_a_ticket_left_by_a_job_that_died_waiting_holds_no_one_up(lock):
    module, path = lock
    queue = module.queue_path(path)
    queue.mkdir(parents=True)
    dead = queue / f"{0:020d}-{1:08d}-{1:012d}-alone"
    dead.touch()
    old = time.time() - module.TICKET_STALE_S - 5
    os.utime(dead, (old, old))
    thread, got = _later(lambda: module.take_shared(path))
    thread.join(5)
    assert got and not dead.exists()
    module._free(got[0][0])


def test_a_place_left_by_a_job_that_died_is_taken_again(lock):
    module, path = lock
    places = module.places_path(path)
    places.mkdir(parents=True)
    old = time.time() - module.STALE_S - 60
    for i in range(module.PLACES):
        (places / str(i)).mkdir()
        os.utime(places / str(i), (old, old))
    path.mkdir()
    os.utime(path, (old, old))
    thread, got = _later(lambda: module.take_shared(path))
    thread.join(5)
    assert got and not path.exists()
    module._free(got[0][0])
    thread, got = _later(lambda: module.take(path))
    thread.join(5)
    assert got and got[0][0] == path


def test_waiting_gives_up_after_the_limit_and_leaves_nothing_behind(lock, monkeypatch):
    module, path = lock
    monkeypatch.setattr(module, "WAIT_S", 0.1)
    place, _ = module.take_shared(path)
    with pytest.raises(SystemExit) as stopped:
        module.take(path)
    assert "stayed held" in str(stopped.value) and not path.exists(), "a job that gave up still keeps others out"
    module._free(place)
    held, _ = module.take(path)
    with pytest.raises(SystemExit):
        module.take_shared(path)
    assert not any(module.places_path(path).iterdir())
    module._free(held)


@pytest.mark.parametrize("flag", [[], ["--shared"]], ids=["alone", "shared"])
def test_the_script_runs_the_command_passes_its_exit_code_and_frees_its_place(tmp_path, flag):
    path = tmp_path / "drawing.lock"
    env = {**os.environ, "GREENWARE_DRAWING_LOCK": str(path)}
    command = [sys.executable, "-c", "import sys; print('ran'); sys.exit(7)"]
    done = subprocess.run([sys.executable, str(SCRIPT), *flag, *command],
                          env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 7 and "ran" in done.stdout
    assert not path.exists()
    shared = path.with_name(path.name + ".shared")
    assert not shared.exists() or not any(shared.iterdir())
