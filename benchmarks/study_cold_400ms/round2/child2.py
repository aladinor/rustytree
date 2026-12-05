"""One cold open of KLOT in a fresh process (strict protocol), round 2.

argv: json kwargs for open_datatree, pause seconds between readonly_session and
the open (0 = strict protocol), optional snapshot id, optional --read.
Imports, Repository.open and readonly_session are outside the timed region;
rustytree itself is not imported beforehand (xarray loads it in the call).
Also reports, outside the protocol, the Repository.open and readonly_session
times, so the end-to-end wall time (repo + session + open) can be derived.
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import icechunk
import xarray as xr

kwargs = json.loads(sys.argv[1])
pause = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
snap = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
t_repo0 = time.perf_counter()
storage = icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True)
repo = icechunk.Repository.open(storage)
t_repo1 = time.perf_counter()
session = repo.readonly_session(snapshot_id=snap) if snap else repo.readonly_session(branch="main")
t_sess1 = time.perf_counter()
if pause:
    time.sleep(pause)
t = time.perf_counter()
print(f"[rustytree mark] call: {t:.6f}", file=sys.stderr, flush=True)
dt = xr.open_datatree(session.store, engine="rustytree", **kwargs)
first = time.perf_counter() - t
print(f"[rustytree mark] end: {time.perf_counter():.6f}", file=sys.stderr, flush=True)
out = {"first": first, "groups": sum(1 for _ in dt.subtree),
       "nvars": sum(len(n.variables) for n in dt.subtree),
       "repo_open": t_repo1 - t_repo0, "session": t_sess1 - t_repo1,
       "snapshot": str(session.snapshot_id)}
if "--read" in sys.argv:
    import os
    if os.environ.get("READ_SLEEP"):
        time.sleep(float(os.environ["READ_SLEEP"]))
    print("READ-START", file=sys.stderr, flush=True)
    t = time.perf_counter()
    da = dt["VCP-212/sweep_0"]["DBZH"]
    v = da.isel(vcp_time=-1).values
    out["read"] = time.perf_counter() - t
    print("READ-END", file=sys.stderr, flush=True)
    import hashlib
    out["read_sha"] = hashlib.sha256(v.tobytes()).hexdigest()[:16]
    out["read_last_time"] = str(dt["VCP-212/sweep_0"]["vcp_time"].values[-1])
print("RESULT " + json.dumps(out), flush=True)
