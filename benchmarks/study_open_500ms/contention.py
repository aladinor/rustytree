import sys, time, warnings, re, os
warnings.filterwarnings("ignore")
import icechunk, xarray as xr
import rustytree._rustytree
gap=float(sys.argv[1])
repo = icechunk.Repository.open(icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True))
s = repo.readonly_session(branch="main"); store=s.store
time.sleep(gap)
t=time.perf_counter()
xr.open_datatree(store, engine="rustytree", lazy_indexes=True, create_default_indexes=False)
print(f"gap {gap}: first open {time.perf_counter()-t:.3f}")
