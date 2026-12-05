"""Open KLOT and print the TCP state (ss -ti) of this process's S3 connections.

usage: ssprobe.py  (RT_PROTO from the environment)
"""
import os, subprocess, sys, time, warnings
warnings.filterwarnings("ignore")
import icechunk, xarray as xr
repo = icechunk.Repository.open(icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True))
s = repo.readonly_session(branch="main")
dt = xr.open_datatree(s.store, engine="rustytree", lazy_indexes=True)
time.sleep(1.0)
out = subprocess.run(["ss", "-tinp"], capture_output=True, text=True).stdout
pid = str(os.getpid())
lines = out.splitlines()
for i, l in enumerate(lines):
    if f"pid={pid}," in l and ":443" in l:
        info = lines[i + 1]
        import re
        g = lambda k: (re.search(rf"\b{k}:([^ ]+)", info) or [None, "-"])[1]
        print("cwnd", g("cwnd"), "ssthresh", g("ssthresh"), "retrans", g("retrans"), "bytes_received", g("bytes_received"), "lost", g("lost"))
