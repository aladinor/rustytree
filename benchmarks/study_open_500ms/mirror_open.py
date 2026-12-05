import sys, time, warnings, json; warnings.filterwarnings("ignore")
T=time.perf_counter()
import icechunk, xarray as xr
kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(sys.argv[1]))
store = repo.readonly_session("main").store
ts=[]
for i in range(4):
    t=time.perf_counter(); dt=xr.open_datatree(store, engine="rustytree", lazy_indexes=True, **kw); ts.append(time.perf_counter()-t)
print("RESULT", json.dumps({"first": ts[0], "repeat": sorted(ts[1:])[1], "nodes": sum(1 for _ in dt.subtree)}))
