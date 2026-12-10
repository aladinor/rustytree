import socket, ssl, time, threading, statistics as st
H="nexrad-arco.s3.us-east-1.amazonaws.com"; P="/KLOT/snapshots/Z9KWHNF6SVY47AHTWRJ0"; SIZE=2726766
ctx=ssl.create_default_context()
def part(a,b,out,i,addr):
    t0=time.perf_counter()
    s=socket.create_connection((addr,443)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY,1)
    t1=time.perf_counter()
    s=ctx.wrap_socket(s,server_hostname=H); t2=time.perf_counter()
    s.sendall(f"GET {P} HTTP/1.1\r\nHost: {H}\r\nRange: bytes={a}-{b}\r\nConnection: close\r\n\r\n".encode())
    n=0; t3=None
    while True:
        d=s.recv(1<<20)
        if t3 is None: t3=time.perf_counter()
        if not d: break
        n+=len(d)
    out[i]=(t1-t0,t2-t0,t3-t0,time.perf_counter()-t0,n)
addr=socket.gethostbyname(H)
for n in (1,2,4,8,16,32):
    tot=[]
    for rep in range(6):
        step=-(-SIZE//n); out=[None]*n
        t=time.perf_counter()
        th=[threading.Thread(target=part,args=(i*step,min(SIZE,(i+1)*step)-1,out,i,addr)) for i in range(n)]
        [x.start() for x in th]; [x.join() for x in th]
        tot.append(time.perf_counter()-t)
    print(f"{n:2d} parts: median {st.median(tot):.3f} min {min(tot):.3f} max {max(tot):.3f} | last: tcp {max(o[0] for o in out):.3f} tls {max(o[1] for o in out):.3f} ttfb {max(o[2] for o in out):.3f}")
