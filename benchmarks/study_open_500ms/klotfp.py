import sys, pickle, warnings; warnings.filterwarnings("ignore")
import icechunk, xarray as xr, fp
repo = icechunk.Repository.open(icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True))
sid = sys.argv[2] if len(sys.argv) > 2 else repo.lookup_branch("main")
s = repo.readonly_session(snapshot_id=sid)
dt = xr.open_datatree(s.store, engine="rustytree", lazy_indexes=True)
d = fp.describe(dt, -1)
pickle.dump(d, open(sys.argv[1], "wb")); print(sid, len(d), sum(len(n["vars"]) for n in d.values()))
