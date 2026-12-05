"""Is a connection slower for its next request after a parallel burst?

usage: reuse_probe.py N PART_KB [GAP_S]

Opens N keep-alive HTTPS connections to S3 at once, fetches PART_KB from each
in parallel (as the snapshot fetch does), waits GAP_S, then on each
connection in turn fetches a 275 KB range (the size of the KLOT chunk the
first read takes) and prints its time. N=1 with PART_KB=2700 is `main`'s case.
"""
import http.client
import ssl
import sys
import threading
import time

HOST = "nexrad-arco.s3.us-east-1.amazonaws.com"
OBJ = "/KLOT/snapshots/H3MJ14Q2GXZMRPDXJZ9G"
n, kb = int(sys.argv[1]), int(sys.argv[2])
gap = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
ctx = ssl.create_default_context()
conns = [http.client.HTTPSConnection(HOST, context=ctx) for _ in range(n)]


def get(c, a, b):
    c.request("GET", OBJ, headers={"Range": f"bytes={a}-{b - 1}"})
    r = c.getresponse()
    data = r.read()
    return len(data)


t0 = time.perf_counter()
ths = [threading.Thread(target=get, args=(c, i * kb * 1024, (i + 1) * kb * 1024)) for i, c in enumerate(conns)]
for t in ths:
    t.start()
for t in ths:
    t.join()
burst = time.perf_counter() - t0
time.sleep(gap)
times = []
for c in conns:
    t = time.perf_counter()
    get(c, 0, 275 * 1024)
    times.append((time.perf_counter() - t) * 1000)
print(f"N={n} part={kb}KB burst {burst:.3f}s; next 275KB GET per connection (ms):", " ".join(f"{x:.0f}" for x in times))
