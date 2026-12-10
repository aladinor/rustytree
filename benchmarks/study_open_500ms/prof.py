import sys, time, warnings, cProfile, pstats, json
warnings.filterwarnings("ignore")
import icechunk, xarray as xr
kw = json.loads(sys.argv[2])
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(sys.argv[1]))
store = repo.readonly_session("main").store
for i in range(3): xr.open_datatree(store, engine="rustytree", **kw)
pr = cProfile.Profile(); pr.enable()
for i in range(3): xr.open_datatree(store, engine="rustytree", **kw)
pr.disable()
ps = pstats.Stats(pr); ps.sort_stats("cumulative").print_stats(55)
