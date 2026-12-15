import pickle,sys,math,numpy as np,glob
r=sys.argv[1]
rows=[]
for N in (32,64,128,256,512):
    try: o=pickle.load(open('/tmp/s123_%d_%s.pkl'%(N,r),'rb'))
    except Exception: continue
    h=1.0/N; m=int(round(0.35*N-0.41)); X1=0.25+0.13*h; W=(m+0.41)*h
    for t in (1.0,):
        linf,typ,l2,x,e,types=o[t]
        Xs=[(X1+t)%1.0,(X1+W+t)%1.0]
        dist=np.min([np.abs((x-X+0.5)%1.0-0.5) for X in Xs],axis=0)
        ae=np.abs(e); i=int(np.argmax(ae))
        # 誤差の 2 乗和（h 重み）のうち、界面から 4 セル以内の割合・最大の半分を超える点の数
        w=np.full(len(x),h)
        share4=(w*ae**2)[dist<=4*h].sum()/(w*ae**2).sum()
        share8=(w*ae**2)[dist<=8*h].sum()/(w*ae**2).sum()
        n_half=int((ae>0.5*linf).sum()); 
        L2=math.sqrt((w*ae**2).sum())
        # 最大の点の、最も近い界面からの符号つき距離（セル）と、その界面の種別
        k=int(np.argmin([abs((x[i]-X+0.5)%1.0-0.5) for X in Xs])); d=((x[i]-Xs[k]+0.5)%1.0-0.5)/h
        rows.append((N,linf,L2,share4,share8,n_half,d,k,typ))
        print("N=%d r=%s t=1: Linf=%.3e L2=%.3e L∞√h/L2=%.2f 界面から4セル以内の e²の割合=%.2f 8セル=%.2f 最大の半分超の点=%d 最大点：界面%d から %.1f セル（種別 %s）"%(N,r,linf,L2,linf*math.sqrt(h)/L2,share4,share8,n_half,k,d,typ))
for a,b in zip(rows,rows[1:]):
    print("N %d→%d：L∞の傾き %.2f L2の傾き %.2f"%(a[0],b[0],math.log(a[1]/b[1])/math.log(b[0]/a[0]),math.log(a[2]/b[2])/math.log(b[0]/a[0])))
