"""（s100 の組み立てを使う）段階 3 の独立の 1 点（#640：B 7722510921 の (確-1)）：D の選んだ解の表（design/checks/640_stage3_selected_solutions.json）を入力に、**自前で層の模型の連立を組み**、密度 1・1・θ=(½,½) の、界面の近くの接線の速度の誤差と次数を出す。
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
def build(c,N):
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
    return dict(h=h,k=k,iI=iI,iJ=iJ,N=N,nn=nn,nt=nt,npr=npr,Mn=Mn,M=M,Dn=Dn,Wr=Wr,us=us,ue_n=ue_n,vs=vs,ve_d=ve_d,P_d=P_d,rows=rows,dofs=dofs,dP=dP,Pe=Pe,xI=(iI+thI)*h,xJ=(iJ+thJ)*h,thI=thI,thJ=thJ)

if __name__=='__main__':
    d=json.load(open(sys.argv[1])); c=d['cases'][int(sys.argv[2])]
    out={}
    for N in [64,128,256]:
        b=build(c,N); h,k=b['h'],b['k']; nn,nt=b['nn'],b['nt']
        rows=b['rows']; ri={i:r for r,i in enumerate(rows)}
        # 厳密解を入れた行の残り：法線 r_n = Mn(u_e−u*) + Dnᵀp̂_e、接線 r_t = 𝓜(v_e−v*) + k W̃ᵀp̂_e、発散 r_d = Dn u_e + k h W̃ v_e。p̂_e＝P（セルの値：切られた部分は平均）
        pe=np.array([b['P_d'][i] for i in rows])
        rn=np.dot(b['Mn'],b['ue_n']-b['us'])+np.dot(b['Dn'].T,pe)
        rt=np.dot(b['M'],b['ve_d']-b['vs'])+k*np.dot(b['Wr'].T,pe)
        rd=np.dot(b['Dn'],b['ue_n'])+k*h*np.dot(b['Wr'],b['ve_d'])
        iI,iJ=b['iI'],b['iJ']; q=float(b['dP'](b['xI']))
        print("N=%d：q=P′(x_I)=%.4f｜法線の行の残り÷h：A の端の節点 %.4f・B の端の節点 %.4f・τ_I %.4f｜D の式：端の節点 q/(12θ)=%.4f・界面の値 −q(1/(12θ)+1/(12θ))=%.4f｜1 つ内側の節点 %.1e"%(N,q,rn[iI]/h,rn[iI+1]/h,rn[N]/h,q/(12*b['thI']),-q*(1/(12*b['thI'])+1/(12*b['thI'])),rn[iI-1]/h))
        out[N]=(np.abs(rt).max(),np.abs(rd).max(),rt,rd)
        # 接線・発散の残りの最大（界面の近く：界面から 3 行以内）
        near=[ri[i] for i in rows if True]
        def nearmax(arr,idxs): return np.abs(arr[idxs]).max()
        nr=[]
        for i in rows:
            nm=b['dofs'][i][1]; cell=iI if nm=='pI' else (iJ if nm=='pJ' else int(nm)%N)
            if min(abs(cell-iI),abs(cell-iJ))<=3: nr.append(i)
        out[N]=(np.abs(rt[nr]).max() if len(nr)else 0,np.abs(rd[[ri[i] for i in nr]]).max())
        print("   近くの行の残りの最大：接線（÷ρh）%.3e・発散（÷h）%.3e"%(out[N][0],out[N][1]/h))
    for a,bb in ((64,128),(128,256)):
        print("次数 N=%d→%d：接線の行の残り（質量 ρh で割った値：私の式の 𝓜 は h=1 の単位なので、そのまま）%.2f・発散の行の残り（÷h）%.2f"%(a,bb,np.log2(out[a][0]/out[bb][0]),np.log2(out[a][1]/out[bb][1])-1))
