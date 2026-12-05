import sys, time, warnings, json, statistics as st, collections
warnings.filterwarnings("ignore")
import icechunk, xarray as xr
import rustytree.backend as B, rustytree._index as I
from xarray.backends import api as A
kw = json.loads(sys.argv[2])
acc = collections.defaultdict(float); stack=[]
def wrap(obj, name, label):
    f = getattr(obj, name)
    def w(*a, **k):
        t=time.perf_counter(); stack.append(0.0)
        try: return f(*a, **k)
        finally:
            el=time.perf_counter()-t; child=stack.pop(); acc[label]+=el-child
            if stack: stack[-1]+=el
    setattr(obj, name, w)
wrap(B, "_rust_open_or_explain", "rust open")
wrap(B._RustyDataStore, "get_variables", "get_variables")
wrap(B, "decode_cf_variables", "decode_cf_variables")
wrap(B, "lazy_indexed_coordinates", "lazy coords")
wrap(B, "Dataset", "Dataset()") if False else None
wrap(B, "_node_to_dataset", "node_to_dataset rest (Dataset() etc)")
wrap(B, "_datatree_from_groups", "tree build")
wrap(A, "_protect_datatree_variables_inplace", "xr protect")
wrap(A, "_datatree_from_backend_datatree", "xr post rest (default idx map)")
wrap(B.RustytreeBackendEntrypoint, "open_datatree", "backend rest")
import mopen, gc
store = mopen.store(sys.argv[1]); time.sleep(0.3); gc.disable()
NW=int(sys.argv[3]) if len(sys.argv)>3 else 3
for i in range(NW): xr.open_datatree(store, engine="rustytree", **kw)
acc.clear(); N=int(sys.argv[4]) if len(sys.argv)>4 else 7; t=time.perf_counter()
for i in range(N): xr.open_datatree(store, engine="rustytree", **kw)
tot=(time.perf_counter()-t)/N
for k,v in sorted(acc.items(), key=lambda kv:-kv[1]): print(f"{k:40s} {v/N*1000:7.1f} ms")
print(f"{'other (xr api entry)':40s} {(tot-sum(acc.values())/N)*1000:7.1f} ms"); print(f"{'TOTAL':40s} {tot*1000:7.1f} ms")
