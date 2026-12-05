"""Fingerprint KLOT (no values read) at a pinned snapshot. argv: OUT.pkl SNAPSHOT_ID"""
import sys, pickle, warnings, os; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icechunk, xarray as xr, fp
repo = icechunk.Repository.open(icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True))
s = repo.readonly_session(snapshot_id=sys.argv[2])
dt = xr.open_datatree(s.store, engine="rustytree", lazy_indexes=True)
d = fp.describe(dt, -1)
pickle.dump(d, open(sys.argv[1], "wb")); print(sys.argv[2], len(d), sum(len(n["vars"]) for n in d.values()))
