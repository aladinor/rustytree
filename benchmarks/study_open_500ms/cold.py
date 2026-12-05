import sys, time, warnings, json, gc; warnings.filterwarnings("ignore")
import icechunk, xarray as xr, mopen
store = mopen.store(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else ""
time.sleep(0.3)
if mode == "nogc": gc.disable()
ts=[]
for i in range(6):
    t=time.perf_counter(); dt=xr.open_datatree(store, engine="rustytree", lazy_indexes=True); ts.append(time.perf_counter()-t)
print(f"first {ts[0]*1000:.0f} repeat {sorted(ts[1:])[2]*1000:.0f}", end=" | ")
