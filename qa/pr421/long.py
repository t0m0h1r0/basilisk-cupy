import sys, math, numpy as np
exec(open(sys.argv[0].replace("long.py", "scan.py")).read().split('if __name__')[0].replace('sys.argv[0].replace("scan.py", "c1.py")','sys.argv[0].replace("long.py", "c1.py")'))
if __name__=="__main__":
    T=Shear(n=(1,2),U=(0.0,0.0)).period()
    print("LONG T =",T,"steps",int(round(T/(0.125/32))))
    jobs=[(m,r,0.125,1e-10,T) for m in ("seq","c1") for r in (1e3,1e4)]+[("c1",1e5,0.03125,1e-10,0.3125),("seq",1e5,0.03125,1e-10,0.3125)]
    with ProcessPoolExecutor(6) as p:
        for j,s,W in p.map(run,jobs): print("LONG",j[:3], s, "W_min %.2e"%W, flush=True)
