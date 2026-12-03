"""The test suite's guards against leaks through the process environment (#142).

Starting a ``dask.distributed`` cluster writes allocator and thread-count
settings into this process's ``os.environ``, and every child process started
later inherits them. ``conftest.py`` has two guards, checked here: an autouse
fixture puts ``os.environ`` back after each test (``restored_environ``), and
``measurement_env`` gives a memory-measuring child none of those settings.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import measurement_env, restored_environ

#: What ``dask.distributed`` writes by default (its
#: ``distributed.nanny.pre-spawn-environ`` option), plus a glibc tunable.
_LEAKED = {
    "MALLOC_TRIM_THRESHOLD_": "65536",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "GLIBC_TUNABLES": "glibc.malloc.trim_threshold=65536",
}

#: Two tests for an inner pytest session: the first leaves a variable in
#: ``os.environ`` without monkeypatch, as a cluster does; the second must not
#: see it. The check binds a local first, so a failure prints that value and
#: not the repr of ``os.environ``.
_LEAKING_TESTS = """
import os

def test_leaves_a_variable():
    os.environ["RUSTYTREE_TEST_LEAKED"] = "1"

def test_does_not_see_it():
    leaked = os.environ.get("RUSTYTREE_TEST_LEAKED")
    assert leaked is None
"""


def test_restored_environ_undoes_additions_changes_and_removals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever a block does to ``os.environ`` is undone when it ends."""
    monkeypatch.setenv("RUSTYTREE_TEST_CHANGED", "before")
    monkeypatch.setenv("RUSTYTREE_TEST_REMOVED", "before")
    monkeypatch.delenv("MALLOC_TRIM_THRESHOLD_", raising=False)
    before = dict(os.environ)
    with restored_environ():
        os.environ.update(_LEAKED)
        os.environ["RUSTYTREE_TEST_CHANGED"] = "after"
        del os.environ["RUSTYTREE_TEST_REMOVED"]
    differ = sorted(
        k for k in before.keys() | os.environ.keys() if os.environ.get(k) != before.get(k)
    )
    assert differ == []


def test_restored_environ_leaves_pytest_current_test_alone() -> None:
    """pytest manages ``PYTEST_CURRENT_TEST`` itself; the block's end must not
    put back the value it had when the block began."""
    with restored_environ():
        os.environ["PYTEST_CURRENT_TEST"] = "set inside the block"
    current = os.environ.get("PYTEST_CURRENT_TEST")
    assert current == "set inside the block"


def test_a_test_cannot_leave_a_variable_for_the_next(tmp_path: Path) -> None:
    """In a pytest session using this suite's ``conftest.py``, a variable one
    test writes into ``os.environ`` is gone when the next test runs."""
    (tmp_path / "conftest.py").write_text(Path(__file__).with_name("conftest.py").read_text())
    (tmp_path / "test_leak.py").write_text(_LEAKING_TESTS)
    env = {k: v for k, v in os.environ.items() if k != "RUSTYTREE_TEST_LEAKED"}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_leak.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
    )
    # Relay only the summary line: the rest of the inner output could hold
    # values from the environment.
    lines = result.stdout.strip().splitlines()
    summary = lines[-1] if lines else "(no output)"
    code = result.returncode
    assert code == 0, summary
    assert "2 passed" in summary, summary


def test_measurement_env_drops_allocator_and_thread_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child started with ``measurement_env()`` sees none of the leaked
    settings, and keeps the rest of the environment. Only variable names
    cross back, so a failure prints names, not values."""
    for name, value in _LEAKED.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RUSTYTREE_TEST_KEPT", "yes")
    child = subprocess.run(
        [sys.executable, "-c", "import json, os; print(json.dumps(sorted(os.environ)))"],
        capture_output=True,
        text=True,
        check=True,
        env=measurement_env(),
    )
    seen = set(json.loads(child.stdout))
    assert sorted(_LEAKED.keys() & seen) == []
    assert "RUSTYTREE_TEST_KEPT" in seen
