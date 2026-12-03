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
added at its peak. The difference does not depend on the host's CPU count:
the pools sized by it already exist before the second open. The child's
environment has no ``MALLOC_*`` variables and no variable that sets a thread
count (``RAYON_NUM_THREADS``, ``TOKIO_WORKER_THREADS``, ``OMP_NUM_THREADS``
and the like), so neither this process nor the developer's shell can change
what it counts. The repositories are opened by path, not through an
icechunk-python ``session.store``: with a session made in Python, threads of
icechunk-python's own runtime (named ``tokio-rt-worker``) appeared during
the open, 6 to 95 of them from one run to the next, while rustytree's call
on the same session's bytes started none; they would be counted at random.
No test here touches the network.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import icechunk
import numpy as np
import pytest
import zarr

#: Groups holding arrays in the large repository. Each is one job of the
#: walk; before #137 each started a blocking thread.
GROUPS = 150

#: The most threads the open of the large repository may add over the open
#: of the one-group repository. With ``max_concurrency=4`` the eager
#: pre-fetch reads at most four coordinates at once, and a local file read
#: runs on tokio's blocking pool, so a handful of blocking threads are
#: expected; the rest is margin. Before #137 the walk alone added one thread
#: per group (about ``GROUPS``).
MAX_ADDED_THREADS = 24

CHILD = """
import os
import sys
import threading
import time

import xarray as xr


def threads():
    return len(os.listdir("/proc/self/task"))


small, large = sys.argv[1], sys.argv[2]
xr.open_datatree(small, engine="rustytree", max_concurrency=4)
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
    tree = xr.open_datatree(large, engine="rustytree", max_concurrency=4)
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
    holding two one-chunk coordinates and a data variable."""
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    root = zarr.create_group(store=session.store, zarr_format=3)
    for i in range(groups):
        group = root.create_group(f"g{i}")
        for name, size in (("y", 4), ("x", 3)):
            coord = group.create_array(
                name, shape=(size,), chunks=(size,), dtype="int64", dimension_names=(name,)
            )
            coord[:] = np.arange(size) + i
        data = group.create_array(
            "v", shape=(4, 3), chunks=(4, 3), dtype="float32", dimension_names=("y", "x")
        )
        data[:] = i
    session.commit("groups")
    return path


def _child_env() -> dict[str, str]:
    """This environment without allocator settings or thread counts."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MALLOC_") and "THREADS" not in key
    }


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
