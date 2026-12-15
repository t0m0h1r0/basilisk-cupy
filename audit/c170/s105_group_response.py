"""V4 の抜き取り（#640 B 7724336079）：D の「行の残りの次数 → 離れた所の次数」の表を、**自分の層の模型（s100）で、群ごとに分けて**測る：誤差 = −K⁻¹r を、r の群（法線の運動量の行・接線の運動量の行・発散の行）ごとに分け、界面の近く・離れた所の、接線の速度・法線の速度への寄与の大きさと次数。
方式の名：発散は MAC の積分の形・読みの中は CCD（D の選んだ解の表・θ=(½,½)・密度 1・1）。D の言う「離れた所への寄与を、群ごとに分けた測りは無い」の、私の組での 1 回。式：K x = rhs の x_e（厳密解）に対する残り r = K x_e − rhs（s101）。"""
import json, sys, numpy as np
import s101_rows as R
def groups(c,N):
    b=R.build(c,N); h,k=b['h'],b['k']; nn,nt=b['nn'],b['nt']; npr=b['npr']
    K=np.block([[b['Mn'],np.zeros((nn,nt)),b['Dn'].T],[np.zeros((nt,nn)),b['M'],k*b['Wr'].T],[b['Dn'],k*h*b['Wr'],np.zeros((npr,npr))]])
    xe=np.concatenate([b['ue_n'],b['ve_d'],np.array([b['P_d'][i] for i in b['rows']])])
    rhs=np.concatenate([np.dot(b['Mn'],b['us']),np.dot(b['M'],b['vs']),np.zeros(npr)])
    r=np.dot(K,xe)-rhs; Kinv=np.linalg.inv(K)
    iI,iJ=b['iI'],b['iJ']; rows=b['rows']; dofs=b['dofs']
    nd=[g for g in range(N) if min(abs(g-iI),abs(g-(iI+1)),abs(g-iJ),abs(g-(iJ+1)))<=3]; fd=[g for g in range(N) if min(abs(g-iI),abs(g-iJ))>N/8]
    tn=[];tf=[]
    for i in range(nt):
        nm=dofs[i][1]
        if nm in('tI','tJ'): continue
        cell=iI if nm=='pI' else (iJ if nm=='pJ' else int(nm)%N); dist=min(abs(cell-iI),abs(cell-iJ))
        if dist<=3: tn.append(nn+i)
        elif dist>N/8: tf.append(nn+i)
    out={}
    for gname,sl in (('法線の行',slice(0,nn)),('接線の行',slice(nn,nn+nt)),('発散の行',slice(nn+nt,nn+nt+npr)),('全部',slice(0,nn+nt+npr))):
        rg=np.zeros_like(r); rg[sl]=r[sl]; e=-np.dot(Kinv,rg)
        out[gname]=dict(u_near=np.abs(e[nd]).max(),u_far=np.abs(e[fd]).max(),v_near=np.abs(e[tn]).max(),v_far=np.abs(e[tf]).max(),rmax=np.abs(rg).max())
    return out
if __name__=='__main__':
    d=json.load(open(sys.argv[1])); c=d['cases'][0]; res={}
    for N in (64,128,256,512):
        res[N]=groups(c,N)
        for g,v in res[N].items(): print("N=%d %s：残りの最大 %.2e｜誤差への寄与：法線 近く %.2e・離れた所 %.2e／接線 近く %.2e・離れた所 %.2e"%(N,g,v['rmax'],v['u_near'],v['u_far'],v['v_near'],v['v_far']),flush=True)
    for g in res[64]:
        print("次数 %s（N=128→256）：法線 近く %.2f・離れた所 %.2f／接線 近く %.2f・離れた所 %.2f"%(g,*[np.log2(res[128][g][q]/res[256][g][q]) for q in ('u_near','u_far','v_near','v_far')]))
