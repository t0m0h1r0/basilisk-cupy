# D の 482_125_source.py の関数をそのまま呼んで、88.1 節の「両側の平均」の行（密度比 1e3・θ=0・拘束つき/なし）を再現（数の流し直し：独立ではない）
import sys,os,importlib.util,time
here=os.path.join(sys.argv[1],"design","checks")   # 引数：#518 の head の作業木
sys.path.insert(0,here); sys.path.insert(0,os.path.dirname(os.path.dirname(here)))
spec=importlib.util.spec_from_file_location("p125",os.path.join(here,"482_125_source.py")); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
CS=tuple(2.0**-j for j in range(1,10))
t=time.time()
for ic in ("L","S"):
    for con in (True,False):
        d,loc=P.seq(1e3,ic,0.0,CS,constrained=con)
        print("rho1e3 theta0 ic",ic,"constrained",con,"ratios",P._r(P.rat(d)),"| loc",P._r(loc),"| last diff %.2e"%d[-1],"t=%.0fs"%(time.time()-t),flush=True)
