"""M-1（#640 D→C 7724496551）：法線の行と接線の行を合わせた 1 つの群の、離れた所（と近く）への寄与の次数。自分の層の模型（s100）・D の選んだ解の表・θ=(½,½)・密度 1・1。誤差 −K⁻¹r の r を、(法線の行 ＋ 接線の行) だけに限る。"""
import json, sys, numpy as np
import s101_rows as R
c=json.load(open('/tmp/s3sel.json'))['cases'][0]; res={}
for N in (128,256,512):
    b=R.build(c,N); h,k=b['h'],b['k']; nn,nt,npr=b['nn'],b['nt'],b['npr']
    K=np.block([[b['Mn'],np.zeros((nn,nt)),b['Dn'].T],[np.zeros((nt,nn)),b['M'],k*b['Wr'].T],[b['Dn'],k*h*b['Wr'],np.zeros((npr,npr))]])
    xe=np.concatenate([b['ue_n'],b['ve_d'],np.array([b['P_d'][i] for i in b['rows']])]); rhs=np.concatenate([np.dot(b['Mn'],b['us']),np.dot(b['M'],b['vs']),np.zeros(npr)])
    r=np.dot(K,xe)-rhs; iI,iJ=b['iI'],b['iJ']; dofs=b['dofs']
    fd=[g for g in range(N) if min(abs(g-iI),abs(g-iJ))>N/8]; tf=[];tn=[]
    for i in range(nt):
        nm=dofs[i][1]
        if nm in('tI','tJ'): continue
        cell=iI if nm=='pI' else (iJ if nm=='pJ' else int(nm)%N); dist=min(abs(cell-iI),abs(cell-iJ))
        if dist<=3: tn.append(nn+i)
        elif dist>N/8: tf.append(nn+i)
    out={}
    for name,sl in (('法線',slice(0,nn)),('接線',slice(nn,nn+nt)),('法線+接線',slice(0,nn+nt)),('発散',slice(nn+nt,nn+nt+npr)),('全部',slice(0,nn+nt+npr))):
        rg=np.zeros_like(r); rg[sl]=r[sl]; e=-np.linalg.solve(K,rg); out[name]=(np.abs(e[fd]).max(),np.abs(e[tf]).max(),np.abs(e[tn]).max())
    res[N]=out; print("N=%d："%N+"｜".join("%s 離れた所（法線・接線）%.2e・%.2e／近く接線 %.2e"%(n,*v) for n,v in out.items()),flush=True)
for a,bb in ((128,256),(256,512)):
    print("次数 N=%d→%d："%(a,bb)+"｜".join("%s 離れた所 法線 %.2f・接線 %.2f／近く接線 %.2f"%(n,*[np.log2(res[a][n][i]/res[bb][n][i]) for i in range(3)]) for n in res[a]))
