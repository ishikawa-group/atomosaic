import random,itertools,time
random.seed(1)
def nb(dims,pbc):
    S=list(itertools.product(*map(range,dims)));ix={s:i for i,s in enumerate(S)};N=[set() for _ in S]
    for s in S:
        for k in range(3):
            t=list(s);t[k]+=1
            if pbc[k]: t[k]%=dims[k]
            t=tuple(t)
            if t in ix and t!=s: N[ix[s]].add(ix[t]);N[ix[t]].add(ix[s])
    return N
def ok(c,N):
    c=set(c); return all(not(N[i]&c) for i in c)
def greedy(n,N):
    av=set(range(len(N)));c=[]
    while len(c)<n:
        if not av: return None
        i=random.choice(sorted(av));c.append(i);av-=N[i]|{i}
    return c
for name,d,p,ks in [("bulk 4x4x4 (64 B)",(4,4,4),(1,1,1),(8,12,16,20)),("slab 5x4, top 3 layers (60 B)",(5,4,3),(1,1,0),(6,12,15,18,20,24))]:
    N=nb(d,p)
    for k in ks:
        T=200000 if k<=12 else 1000000
        t=time.time();h=sum(ok(random.sample(range(len(N)),k),N) for _ in range(T));dt=time.time()-t
        G=5000;t=time.time();g=sum(greedy(k,N) is not None for _ in range(G));gt=time.time()-t
        print(f"{name} nY={k}: random {h}/{T}={h/T:.2e}, time for 100 = {'%.1fs'%(100*dt/h) if h else '>%.0fs'%(100*dt)} | place-one-by-one success {g/G:.3f}, time for 100 = {'%.2fs'%(100*gt/g) if g else 'none'}")
# old doping.py non-MIC effect: 8 Y in 4x4x4
A=nb((4,4,4),(0,0,0));B=nb((4,4,4),(1,1,1));a=b=0
while a<3000:
    c=random.sample(range(64),8)
    if ok(c,A): a+=1; b+=not ok(c,B)
print("8Y 4x4x4 accepted by non-periodic check but with a cross-boundary neighbour:",b/a)
