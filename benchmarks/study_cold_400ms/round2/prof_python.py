"""Where the Python side of an open goes, on the local 185-group store.

usage: prof_python.py STORE_DIR MODE [N]

MODE: time  -> N repeat opens, prints each wall time (session cached, so the
               walk is ~20 ms and the rest is Python);
      prof  -> one warm-up open, then a cProfile of one repeat open, top
               functions by cumulative and by own time.
RT_PROTO comes from the environment.
"""
import cProfile
import pstats
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import icechunk
import xarray as xr

store_dir, mode = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(store_dir))
session = repo.readonly_session(branch="main")


def once():
    return xr.open_datatree(session.store, engine="rustytree", lazy_indexes=True)


once()
if mode == "time":
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        once()
        ts.append(time.perf_counter() - t)
    ts.sort()
    print("repeat opens ms:", " ".join(f"{x * 1e3:.0f}" for x in ts), "median", f"{ts[len(ts) // 2] * 1e3:.0f}")
else:
    pr = cProfile.Profile()
    pr.enable()
    once()
    pr.disable()
    st = pstats.Stats(pr)
    st.sort_stats("cumulative").print_stats(45)
    st.sort_stats("tottime").print_stats(30)
