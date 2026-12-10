import sys, time, warnings, statistics as st, json
warnings.filterwarnings("ignore")
import icechunk, xarray as xr
kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"lazy_indexes": True}
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(sys.argv[1]))
store = repo.readonly_session("main").store
ts = []
for i in range(9):
    t = time.perf_counter(); dt = xr.open_datatree(store, engine="rustytree", **kw); ts.append(time.perf_counter() - t)
print(f"first {ts[0]:.3f} repeat median {st.median(ts[1:]):.3f} min {min(ts[1:]):.3f}  nodes {sum(1 for _ in dt.subtree)}")
