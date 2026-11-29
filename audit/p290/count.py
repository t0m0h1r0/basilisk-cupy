import math, json, numpy as np, sys
def mind(th, off, n):
    t=math.radians(th); a,b=math.sin(t),math.cos(t); c=a*0.5+b*(0.5+off)
    best=9e9
    # signed value at the corners; walk the four edges
    corners=[(0,0),(1,0),(1,1),(0,1)]
    for k in range(4):
        p=np.array(corners[k],float); q=np.array(corners[(k+1)%4],float)
        fp=a*p[0]+b*p[1]-c; fq=a*q[0]+b*q[1]-c
        if abs(fp)<1e-12 or abs(fq)<1e-12: best=0.0 if min(abs(fp),abs(fq))<1e-12 else best; continue
        if fp*fq<0:
            s=fp/(fp-fq); best=min(best,min(s,1-s))
    return best*n
rng=np.random.default_rng(0); J=[]
for n in (32,64):
    for th in np.arange(0,90.01,2.5):
        for off in np.concatenate([np.linspace(-0.45,0.45,13),rng.uniform(-0.45,0.45,12)]):
            J.append((n,float(th),float(off)))
d=[(n,th,off,mind(th,off,n)) for n,th,off in J]
for x in (0.5,1,2): print(x, sum(v<x for *_,v in d), {n:sum(v<x for m,*_,v in d if m==n) for n in (32,64)})
R=json.load(open(sys.argv[1]))
print(R["audit1850"]["with_interface"], R["audit1850"]["by_n"])
G=[(th,0.0137) for th in (0,10,26.565,45)]+[(th,o) for th in (26.565,45) for o in (0.1171,0.2313)]
print([(th,o,n,round(mind(th,o,n),3)) for th,o in G for n in (32,64,128) if mind(th,o,n)<1])
