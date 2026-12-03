"""An open does not start a thread per group (#137).

The icechunk walk builds each group's arrays from the snapshot. That is CPU
work with no I/O, and it used to run as one ``spawn_blocking`` job per group
holding arrays, all started at once, so tokio's blocking pool started a
thread for each (about 240 threads in the process after an open of a
185-group tree). The thread count of an open must no longer grow with the
number of groups.

Each case runs in a fresh interpreter so that the runtimes and thread pools
rustytree and its dependencies start lazily are started by that process
alone. The child first opens a one-group repository, which starts all of
them, then opens a repository of many groups and reports how many threads it
added at its peak. The pools sized by the host's CPU count already exist
before the second open, so they are not counted.

The groups hold data variables only, no self-named coordinate. A default
open pre-fetches self-named coordinates, and on local disk every file read
runs on tokio's blocking pool (``object_store``'s ``LocalFileSystem``), which
starts more threads when its threads are busy: with two such coordinates per
group, the open of 150 groups added up to 99 blocking threads on one or two
CPUs or on busy CPUs, with this fix in place. Without them, the per-group
array build is the only per-group work of the open, which is what is
measured.

The child's environment is ``measurement_env()`` (no allocator settings,
none of the thread counts ``dask.distributed`` leaves behind) without any
other variable whose name holds ``THREADS`` either: ``RAYON_NUM_THREADS``
and ``TOKIO_WORKER_THREADS`` from the developer's shell would size rayon's
pool and the tokio runtimes, so without them the child starts the pools a
default process starts. The repositories are opened by path, not through an
icechunk-python ``session.store``: with a session made in Python, threads of
icechunk-python's own runtime (named ``tokio-rt-worker``) appeared during
the open, 6 to 95 of them from one run to the next, while rustytree's call
on the same session's bytes started none; they would be counted at random.
No test here touches the network.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import icechunk
import pytest
import zarr
from conftest import measurement_env

#: Groups holding arrays in the large repository. Each is one job of the
#: walk; before #137 each started a blocking thread.
GROUPS = 150

#: The most threads the open of the large repository may add over the open
#: of the one-group repository. The open reads a few files (the repository's
#: and the snapshot), each on tokio's blocking pool: measured 0 to 2 added
#: threads pinned to 1, 2 or 4 CPUs, with 4 CPUs kept busy, and unpinned (10
#: runs each); the rest is margin. Before #137 the walk added about one thread
#: per group (75 to 149 in the same settings).
MAX_ADDED_THREADS = 12

CHILD = """
import os
import sys
import threading
import time

import xarray as xr


def threads():
    return len(os.listdir("/proc/self/task"))


small, large = sys.argv[1], sys.argv[2]
xr.open_datatree(small, engine="rustytree")
before = peak = threads()
done = threading.Event()


def sample():
    global peak
    while not done.is_set():
        peak = max(peak, threads())
        time.sleep(0.0005)


sampler = threading.Thread(target=sample, daemon=True)
sampler.start()
try:
    tree = xr.open_datatree(large, engine="rustytree")
    peak = max(peak, threads())
finally:
    done.set()
    sampler.join()
assert len(tree.groups) == int(sys.argv[3]) + 1, tree.groups
# The sampler thread itself is not added by the open.
print(peak - before - 1)
"""


def _repo(path: Path, groups: int) -> Path:
    """An icechunk repository with ``groups`` groups under the root, each
    holding two data variables over dimensions ``y`` and ``x``, which have no
    coordinate arrays (so a default open pre-fetches nothing)."""
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    root = zarr.create_group(store=session.store, zarr_format=3)
    for i in range(groups):
        group = root.create_group(f"g{i}")
        for name in ("v", "w"):
            data = group.create_array(
                name, shape=(4, 3), chunks=(4, 3), dtype="float32", dimension_names=("y", "x")
            )
            data[:] = i
    session.commit("groups")
    return path


def _child_env() -> dict[str, str]:
    """``measurement_env()`` without any thread-count variable."""
    return {key: value for key, value in measurement_env().items() if "THREADS" not in key}


@pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="needs Linux /proc")
def test_open_threads_do_not_grow_with_groups(tmp_path: Path) -> None:
    small = _repo(tmp_path / "small", 1)
    large = _repo(tmp_path / "large", GROUPS)
    result = subprocess.run(
        [sys.executable, "-c", CHILD, str(small), str(large), str(GROUPS)],
        capture_output=True,
        text=True,
        check=True,
        env=_child_env(),
        timeout=300,
    )
    added = int(result.stdout.strip())
    assert added <= MAX_ADDED_THREADS, (
        f"opening {GROUPS} groups added {added} threads to the process"
    )
