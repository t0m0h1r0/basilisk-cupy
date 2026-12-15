"""段階 3 の独立の 1 点（#640：B 7722510921 の (確-1)）：D の選んだ解の表（design/checks/640_stage3_selected_solutions.json）を入力に、**自前で層の模型の連立を組み**、密度 1・1・θ=(½,½) の、界面の近くの接線の速度の誤差と次数を出す。
方式の名：発散は MAC の積分の形・読みの中だけに高次を入れる形。読みの中は CCD（内部の 2 行はライブラリ）：持ち上げた変数の上の読み・連立を拘束として保つ形（実効の読み W_eff は s98 の自前の組み立て）。層の模型・静止・線形・射影の 1 段・周期・界面 2 つ・k=2π。
自前の組み立て（D の台本は使わない）：相 A（J の右から I の左へ回り込む）・相 B（I と J の間）。法線：節点 g（0..N−1）の点の値 u_g とトレース τ_I・τ_J。質量 M_n＝h×（内部は単位・両相の端は S-α2b の H_B(θ=½) の 2×2 の塊〔(u_端, τ)〕）。接線：切られていないセルの中心の点の値・切られた部分の平均・相ごとのトレース λ。読み W̃・計量 𝓜_t は、D の表の相対の並びを、層の長さに合わせて貼り直して作る（端の窓は端から数えた番号）。
式：発散の行 D_n u + k h W̃ v = 0、法線 M_n u = M_n u* − D_nᵀ p̂、接線 𝓜_t v = 𝓜_t v* − k W̃ᵀ p̂。製造解：u_e=sin(2πx+0.3)、v_e=−u_e′/k、P=0.3cos(2πx+1.1)（ρ=1）、u*=u_e−P′、v*=v_e+kP。"""
import json, sys, numpy as np
from fractions import Fraction as F
import s98_check_ccd_solutions as T
fr=lambda s: float(F(s)) if isinstance(s,str) and ('/' in s or s.lstrip('-').isdigit()) else float(s)
HB=np.array([[1.0237511447,-0.1070844780],[-0.1070844780,0.1904178113]])   # S-α2b の H_B(θ=½)（D 7717010538 の θ=0.500 の行）
def extend(c,N,iI,iJ):
    thI=fr(c['theta_I']); thJ=fr(c['theta_J']); t0,i0t,j0t,Nt=c['N'],c['i0'],c['j0'],c['N']
    tb_first,tb_last,ta_first,ta_last=i0t+1,j0t-1,j0t+1,Nt+i0t-1
    nb_first,nb_last,na_first,na_last=iI+1,iJ-1,iJ+1,N+iI-1
    def mp(ph,nm):
        if nm in('pI','pJ','tI','tJ'): return nm
        n=int(nm); f,l,nf,nl=(tb_first,tb_last,nb_first,nb_last) if ph=='B' else (ta_first,ta_last,na_first,na_last)
        df,dl=n-f,l-n
        return str(nf+df) if df<=dl else str(nl-dl)
    P=lambda r:[r[0],mp(r[0],r[1])]
    U=c['unknowns']; out={}
    out['W']=[[P(r),P(cc),v] for r,cc,v in U['W']]
    out['Wz']=[[P(r),[cc[0],P(cc[1])],v] for r,cc,v in U['Wz']]
    out['Cv']=[[[P(r[0]),r[1]],P(cc),v] for r,cc,v in U['Cv']]
    out['Cz']=[[[P(r[0]),r[1]],[cc[0],P(cc[1])],v] for r,cc,v in U['Cz']]
    out['C']=[[P(a),P(b),v] for a,b,v in U['C']]; out['X']=[[P(a),P(b),v] for a,b,v in U['X']]
    # 自由度の並び（相ごとに格子の順）・位置・体積（h=1 の単位）
    xI=iI+thI; xJ=iJ+thJ
    dofs=[('B','tI',xI,0.0),('B','pI',iI+thI+(1-thI)/2,1-thI)]+[('B',str(i),i+0.5,1.0) for i in range(nb_first,nb_last+1)]+[('B','pJ',iJ+thJ/2,thJ),('B','tJ',xJ,0.0)]
    dofs+=[('A','tJ',xJ,0.0),('A','pJ',iJ+thJ+(1-thJ)/2,1-thJ)]+[('A',str(i),i+0.5,1.0) for i in range(na_first,na_last+1)]+[('A','pI',N+iI+thI/2,thI),('A','tI',N+xI,0.0)]
    return dict(unknowns=out,N=N),dofs
def tangential(c,N,iI,iJ):
    cx,dofs=extend(c,N,iI,iJ); n=len(dofs); idx={(d[0],d[1]):i for i,d in enumerate(dofs)}
    o=dict(dofs=dofs,idx=idx,n=n); Weff,conds,A=T.eff_W(cx,o)
    vol=np.array([d[3] for d in dofs]); rho=np.array([fr(c['rho_A']) if d[0]=='A' else fr(c['rho_B']) for d in dofs])
    M=np.diag(rho*vol)
    for a,b,v in cx['unknowns']['C']:
        i,j=idx[tuple(a)],idx[tuple(b)]; M[i,j]+=float(v)*(rho[i] if False else 1.0)
        if i!=j: M[j,i]+=float(v)
    for a,b,v in cx['unknowns']['X']:
        i,j=idx[tuple(a)],idx[tuple(b)]; M[i,j]+=float(v); M[j,i]+=float(v)
    return dofs,idx,Weff,M,conds
def solve(c,N):
    h=1.0/N; k=2*np.pi; thI=fr(c['theta_I']); thJ=fr(c['theta_J']); iI=int(0.3*N); iJ=int(0.7*N)
    dofs,idx,W,M,conds=tangential(c,N,iI,iJ); nt=len(dofs)
    ue=lambda x: np.sin(2*np.pi*x+0.3); ve=lambda x: -np.cos(2*np.pi*x+0.3); Pe=lambda x: 0.3*np.cos(2*np.pi*x+1.1); dP=lambda x: -0.3*2*np.pi*np.sin(2*np.pi*x+1.1)
    def avg(f,x0,x1,m=400):
        t=(np.arange(m)+0.5)/m; return f(x0+(x1-x0)*t).mean()
    # 接線の自由度の厳密な値・P の値（h を掛けて物理の座標へ）
    ve_d=np.zeros(nt); P_d=np.zeros(nt)
    for i,(ph,nm,pos,vl) in enumerate(dofs):
        if nm in('tI','tJ'):
            x=((iI+thI) if nm=='tI' else (iJ+thJ))*h; ve_d[i]=ve(x); P_d[i]=Pe(x)
        elif nm in('pI','pJ'):
            if nm=='pI': x0,x1=(iI*h,(iI+thI)*h) if ph=='A' else ((iI+thI)*h,(iI+1)*h)
            else: x0,x1=(iJ*h,(iJ+thJ)*h) if ph=='B' else ((iJ+thJ)*h,(iJ+1)*h)
            ve_d[i]=avg(ve,x0,x1); P_d[i]=avg(Pe,x0,x1)
        else:
            x=(int(nm)%N+0.5)*h; ve_d[i]=ve(x); P_d[i]=Pe(x)
    rows=[i for i,d in enumerate(dofs) if d[3]>0]; npr=len(rows); ri={i:r for r,i in enumerate(rows)}
    # 法線：節点 0..N−1・τ_I=N・τ_J=N+1
    nn=N+2; Dn=np.zeros((npr,nn)); Mn=np.zeros((nn,nn))
    for g in range(N): Mn[g,g]=h
    for (ga,gb,tau) in ((iI,iI+1,N),(iJ,iJ+1,N+1)):       # 端の塊：(u_端,τ)
        for g,order in ((ga,(g_:=ga,tau)),(gb,(tau,gb))):
            pass
    # A の端（I の左）：(u_iI,τ_I)・B の端（I の右）：(τ_I,u_iI+1)・B の端（J の左）：(u_iJ,τ_J)・A の端（J の右）：(τ_J,u_iJ+1)
    for (gn,tau) in ((iI,N),(iI+1,N),(iJ,N+1),(iJ+1,N+1)):
        Mn[gn,gn]=h*HB[0,0]; Mn[gn,tau]+=h*HB[0,1]; Mn[tau,gn]+=h*HB[0,1]; Mn[tau,tau]+=h*HB[1,1]
    for i in rows:
        ph,nm,pos,vl=dofs[i]; r=ri[i]
        if nm=='pI':
            if ph=='A': Dn[r,N]+=1; Dn[r,iI]+=-1
            else: Dn[r,iI+1]+=1; Dn[r,N]+=-1
        elif nm=='pJ':
            if ph=='B': Dn[r,N+1]+=1; Dn[r,iJ]+=-1
            else: Dn[r,iJ+1]+=1; Dn[r,N+1]+=-1
        else:
            cc=int(nm)%N; Dn[r,(cc+1)%N]+=1; Dn[r,cc]+=-1
    # 製造解
    xn=np.arange(N)*h; us=np.zeros(nn); us[:N]=ue(xn)-dP(xn); us[N]=ue((iI+thI)*h)-dP((iI+thI)*h); us[N+1]=ue((iJ+thJ)*h)-dP((iJ+thJ)*h)
    ue_n=np.zeros(nn); ue_n[:N]=ue(xn); ue_n[N]=ue((iI+thI)*h); ue_n[N+1]=ue((iJ+thJ)*h)
    vs=ve_d+k*P_d
    Wr=W[rows]
    # 全体の連立：[Mn 0 Dnᵀ; 0 𝓜 k W̃ᵀ; Dn kh W̃ 0][u;v;p]=[Mn u*; 𝓜 v*; 0]
    Z=np.zeros
    K=np.block([[Mn,Z((nn,nt)),Dn.T],[Z((nt,nn)),M,k*Wr.T],[Dn,k*h*Wr,Z((npr,npr))]])
    rhs=np.concatenate([np.dot(Mn,us),np.dot(M,vs),Z(npr)])
    sol=np.linalg.solve(K,rhs); u=sol[:nn]; v=sol[nn:nn+nt]; p=sol[nn+nt:]
    pi=np.linalg.solve(M,np.dot(Wr.T,p))       # 接線の運動量の式が見る圧力（ρ=1）
    # 誤差（近く：界面から 3 行・離れた所：N/8 より遠い）
    def near_cells(cc,w): return abs(cc-w)<=3
    err={'near':{},'far':{}}
    nd=[g for g in range(N) if min(abs(g-iI),abs(g-(iI+1)),abs(g-iJ),abs(g-(iJ+1)))<=3]
    fd=[g for g in range(N) if min(abs(g-iI),abs(g-iJ))>N/8]
    err['near']['u']=np.abs(u[nd]-ue_n[nd]).max(); err['far']['u']=np.abs(u[fd]-ue_n[fd]).max()
    tn=[];tf=[]
    for i in rows:
        ph,nm,pos,vl=dofs[i]
        cell=iI if nm=='pI' else (iJ if nm=='pJ' else int(nm)%N)
        dist=min(abs(cell-iI),abs(cell-iJ))
        if dist<=3: tn.append(i)
        elif dist>N/8: tf.append(i)
    err['near']['v']=np.abs(v[tn]-ve_d[tn]).max(); err['far']['v']=np.abs(v[tf]-ve_d[tf]).max()
    err['near']['p']=np.abs(pi[tn]-P_d[tn]).max(); err['far']['p']=np.abs(pi[tf]-P_d[tf]).max()
    return err,np.linalg.cond(K),conds
if __name__=='__main__':
    d=json.load(open(sys.argv[1])); c=d['cases'][int(sys.argv[2])]
    Ns=[int(x) for x in sys.argv[3:]] or [64,128,256]; res={}
    for N in Ns:
        e,cond,conds=solve(c,N); res[N]=e; print("N=%d：近く 法線 %.2e・接線 %.2e・圧力の読み %.2e｜離れた所 %.2e・%.2e・%.2e｜連立の条件数 %.1e・相ごとの CCD 条件数 %.1e/%.1e"%(N,e['near']['u'],e['near']['v'],e['near']['p'],e['far']['u'],e['far']['v'],e['far']['p'],cond,conds['A'],conds['B']),flush=True)
    for a,b in zip(Ns[:-1],Ns[1:]):
        print("次数 N=%d→%d：近く 法線 %.2f・接線 %.2f・圧力の読み %.2f｜離れた所 %.2f・%.2f・%.2f"%(a,b,*[np.log2(res[a]['near'][q]/res[b]['near'][q]) for q in 'uvp'],*[np.log2(res[a]['far'][q]/res[b]['far'][q]) for q in 'uvp']))
