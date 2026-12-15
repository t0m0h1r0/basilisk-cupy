import pickle,sys,math,numpy as np
r=sys.argv[1]; t=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
for N in (32,64,128,256):
    try: o=pickle.load(open('/tmp/s123_%d_%s.pkl'%(N,r),'rb'))
    except Exception: continue
    h=1.0/N; m=int(round(0.35*N-0.41)); X1=0.25+0.13*h
    linf,typ,l2,x,e,types=o[t]
    X=(X1+t)%1.0
    d=((x-X+0.5)%1.0-0.5)/h
    idx=np.argsort(d); sel=[i for i in idx if -7<=d[i]<=4]
    print("N=%d (e/h^1.5)： "%N+" ".join("%+.1f:%+.2f%s"%(d[i],e[i]/h**1.5,types[i]) for i in sel))
