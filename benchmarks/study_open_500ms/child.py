import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
T0 = time.perf_counter()
import icechunk
t_ice = time.perf_counter() - T0
t = time.perf_counter()
import xarray as xr
t_xr = time.perf_counter() - t
kwargs = json.loads(sys.argv[1])
pre = set(sys.modules)
t = time.perf_counter()
storage = icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True)
repo = icechunk.Repository.open(storage)
t_repo = time.perf_counter() - t
t = time.perf_counter()
session = repo.readonly_session(branch="main")
t_sess = time.perf_counter() - t
store = session.store
t = time.perf_counter()
dt = xr.open_datatree(store, engine="rustytree", **kwargs)
t_first = time.perf_counter() - t
reps = []
for _ in range(3):
    t = time.perf_counter()
    xr.open_datatree(store, engine="rustytree", **kwargs)
    reps.append(time.perf_counter() - t)
print("RESULT " + json.dumps({
    "imp_ice": t_ice, "imp_xr": t_xr, "repo": t_repo, "sess": t_sess,
    "first": t_first, "repeat": sorted(reps)[1], "groups": sum(1 for _ in dt.subtree),
    "dask": "dask" in sys.modules, "total": time.perf_counter() - T0,
}))
