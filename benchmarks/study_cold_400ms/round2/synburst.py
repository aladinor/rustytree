"""TCP connect time of N simultaneous connections to S3, one IP or spread.

usage: synburst.py N MODE(same|spread) [ROUNDS] [STAGGER_MS]

Plain TCP (no TLS); prints per round the sorted connect times in ms.
"""
import asyncio
import socket
import sys
import time

HOST = "nexrad-arco.s3.us-east-1.amazonaws.com"


async def one(ip, t0):
    loop = asyncio.get_running_loop()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setblocking(False)
    await loop.sock_connect(s, (ip, 443))
    dt = (time.perf_counter() - t0) * 1000
    s.close()
    return dt


async def main():
    n, mode = int(sys.argv[1]), sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    stagger = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else 0.0
    for _ in range(rounds):
        ips = sorted({a[4][0] for a in socket.getaddrinfo(HOST, 443, socket.AF_INET)})
        t0 = time.perf_counter()
        tasks = []
        for i in range(n):
            ip = ips[0] if mode == "same" else ips[i % len(ips)]
            tasks.append(asyncio.create_task(one(ip, t0)))
            if stagger:
                await asyncio.sleep(stagger)
        res = sorted(await asyncio.gather(*tasks))
        print(mode, n, "ms:", " ".join(f"{x:.0f}" for x in res))
        await asyncio.sleep(1.0)


asyncio.run(main())
