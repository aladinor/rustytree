"""One cold open of KLOT in a fresh process (strict protocol).

argv: json kwargs for open_datatree, pause seconds between readonly_session and
the open (0 = strict protocol), optional snapshot id.
Imports, Repository.open and readonly_session are outside the timed region;
rustytree itself is not imported beforehand (xarray loads it in the call).
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import icechunk
import xarray as xr

kwargs = json.loads(sys.argv[1])
pause = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
snap = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
storage = icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True)
repo = icechunk.Repository.open(storage)
session = repo.readonly_session(snapshot_id=snap) if snap else repo.readonly_session(branch="main")
if pause:
    time.sleep(pause)
t = time.perf_counter()
print(f"[rustytree mark] call: {t:.6f}", file=sys.stderr, flush=True)
dt = xr.open_datatree(session.store, engine="rustytree", **kwargs)
first = time.perf_counter() - t
print(f"[rustytree mark] end: {time.perf_counter():.6f}", file=sys.stderr, flush=True)
out = {"first": first, "groups": sum(1 for _ in dt.subtree),
       "nvars": sum(len(n.variables) for n in dt.subtree)}
if "--read" in sys.argv:
    t = time.perf_counter()
    da = dt["VCP-212/sweep_0"]["DBZH"]
    v = da.isel(vcp_time=-1).values
    out["read"] = time.perf_counter() - t
    import hashlib
    out["read_sha"] = hashlib.sha256(v.tobytes()).hexdigest()[:16]
    out["read_last_time"] = str(dt["VCP-212/sweep_0"]["vcp_time"].values[-1])
print("RESULT " + json.dumps(out), flush=True)
