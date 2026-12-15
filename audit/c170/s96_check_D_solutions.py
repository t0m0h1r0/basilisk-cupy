"""D の見つけた解（design/checks/640_stage2_q3_solutions.json、head 3ec59fa）の自前の検算（#640：B 7721867730 の 4 節 (2)）。方式の名：(ii)（発散は MAC の積分の形・読みの中にだけ高次）の模型：内部の読みは陽な 3 点の差分（CCD ではない）。
読み方は D の文書の 5 節の記述だけ（自前の組み立て）：dofs=[相,名,位置,体積]、W_free_rows=[行の相,行の名,列の相,列の名,値]、内部の行は列 c−1,c,c+1 に 1/24,22/24,1/24、𝓜=diag(ρ×体積)+C(上三角→対称)+X(対称)。
条件：(J1) 行の和=vol・(J3) W s=vol s・(J2) Wᵀ1=𝓜(1/ρ)・(J2′) Wᵀ(ρ s)=𝓜 s（s は、その列・行に近い界面からの符号つきの距離。界面 I・J とその周期の像 I+N）・x₀=0・1ᵀC_α1=0（界面ごと・側ごと）。"""
import json, sys, numpy as np
from fractions import Fraction as F
def fr(s): return float(F(s)) if '/' in str(s) or str(s).lstrip('-').isdigit() else float(s)
def load(case):
    c=case; N=c['N']; xI=c['i0']+fr(c['theta_I']); xJ=c['j0']+fr(c['theta_J']); ifs=[xI,xJ,xI+N]
    rho={'A':fr(c['rho_A']),'B':fr(c['rho_B'])}
    dofs=[(d[0],d[1],fr(d[2]),fr(d[3])) for d in c['dofs']]; idx={(d[0],d[1]):i for i,d in enumerate(dofs)}; n=len(dofs)
    def sdist(x): 
        xs=min(ifs,key=lambda t:abs(x-t)); return x-xs, xs
    pos=np.array([d[2] for d in dofs]); vol=np.array([d[3] for d in dofs]); rh=np.array([rho[d[0]] for d in dofs])
    # s：その自由度に近い界面からの符号つきの距離（トレースは 0）
    s=np.array([sdist(p)[0] for p in pos]); near=np.array([sdist(p)[1] for p in pos])
    W=np.zeros((n,n)); free=set()
    for (ra,rn,ca,cn,v) in c['W_free_rows']:
        W[idx[(ra,rn)],idx[(ca,cn)]]=float(v); free.add((ra,rn))
    # 内部の行：同じ相・同じ並びの前後（トレースと切られた部分を除いた純相のセル）
    for ph in 'AB':
        cells=[d for d in dofs if d[0]==ph and d[1] not in('tI','tJ','pI','pJ')]
        for k,d in enumerate(cells):
            if (ph,d[1]) in free: continue
            i=idx[(ph,d[1])]
            W[i,idx[(ph,cells[k-1][1])]]+=1/24; W[i,i]+=22/24; W[i,idx[(ph,cells[k+1][1])]]+=1/24
    rows=[i for i,d in enumerate(dofs) if vol[i]>0]
    Mm=np.diag(rh*vol)
    for (a,an,b,bn,v) in c['C_blocks_upper']:
        i,j=idx[(a,an)],idx[(b,bn)]; Mm[i,j]+=float(v); 
        if i!=j: Mm[j,i]+=float(v)
    Xb=[]
    for (a,an,b,bn,v) in c['X_blocks']:
        i,j=idx[(a,an)],idx[(b,bn)]; Mm[i,j]+=float(v); Mm[j,i]+=float(v); Xb.append((i,j,float(v)))
    return dict(n=n,dofs=dofs,idx=idx,W=W,vol=vol,rh=rh,s=s,near=near,rows=rows,M=Mm,Xb=Xb,ifs=ifs,rho=rho,pos=pos)
json_N=[26]
def check(case):
    json_N[0]=case['N']
    o=load(case); W=o['W']; vol=o['vol']; rh=o['rh']; s=o['s']; M=o['M']; rows=o['rows']; n=o['n']; ones=np.ones(n)
    near_rows=[i for i in rows if abs(s[i])<=4]; near_all=[i for i in range(n) if abs(s[i])<=4]   # s は界面ごとの局所の座標：2 つの界面の中ほど（s の切り替わり）の行・列は除く
    r1=np.abs(np.linalg.multi_dot([W[rows],ones])-vol[rows]).max(); r3=np.abs((np.linalg.multi_dot([W[near_rows],s]))-vol[near_rows]*s[near_rows]).max()
    r2=np.abs(np.linalg.multi_dot([W.T,ones])-np.linalg.multi_dot([M,(1/rh)])).max(); r2p=np.abs((np.linalg.multi_dot([W.T,(rh*s)])-np.linalg.multi_dot([M,s]))[near_all]).max()
    # 固有値（尺度）
    dd=rh*np.where(vol>0,vol,1.0); S=M/np.sqrt(np.outer(dd,dd)); lam=np.linalg.eigvalsh((S+S.T)/2).min()
    rl=min(o['rho'].values()); xmax=max(abs(v)/rl for (_,_,v) in o['Xb'])
    # 界面ごとの x_ℓ/ρ_r − x_r/ρ_ℓ・1 次の運動量の読み c_lin
    out=[]; N=json_N[0]
    for key,leftph in ((0,'A'),(1,'B')):
        xs0=[o['ifs'][0],o['ifs'][1]][key]
        ph=[i for i in range(n) if abs(((o['near'][i]-xs0)+N/2)%N-N/2)<1e-9]
        left=[i for i in ph if (o['s'][i]<-1e-12) or (abs(o['s'][i])<1e-12 and o['dofs'][i][0]==leftph)]
        right=[i for i in ph if i not in left]
        rl_,rr_=rh[left[0]],rh[right[0]]
        X=np.zeros((n,n))
        for (i,j,v) in o['Xb']:
            if (i in left and j in right): X[i,j]+=v
            elif (j in left and i in right): X[j,i]+=v
        xl=float(np.linalg.multi_dot([s[left],X[np.ix_(left,right)],np.ones(len(right))])); xr=float(np.linalg.multi_dot([np.ones(len(left)),X[np.ix_(left,right)],s[right]]))
        Cm=M-np.diag(rh*vol); Cl=Cm[np.ix_(left,left)]; Cr=Cm[np.ix_(right,right)]
        clin=float(np.linalg.multi_dot([np.ones(len(left)),Cl,s[left]]))+float(np.linalg.multi_dot([np.ones(len(right)),Cr,s[right]]))+xl+xr
        out.append((xs0,rl_,rr_,xl/rr_-xr/rl_,clin,(rr_-rl_)/24,float(np.linalg.multi_dot([np.ones(len(left)),Cl,np.ones(len(left))])),float(np.linalg.multi_dot([np.ones(len(right)),Cr,np.ones(len(right))])),xl))
    return dict(r1=r1,r3=r3,r2=r2,r2p=r2p,lam=lam,xmax=xmax,ifc=out)
if __name__=='__main__':
    d=json.load(open(sys.argv[1]))
    for c in d['cases']:
        r=check(c); ck=c['check']
        print("ρ比 %s θ=(%s,%s)：(J1) %.1e・(J3) %.1e・(J2) %.1e・(J2′) %.1e｜尺度つき最小固有値 %.4f（D：%.4f）｜X÷ρ_軽 最大 %.4f（D：%.4f）"%(c['density_ratio'],c['theta_I'],c['theta_J'],r['r1'],r['r3'],r['r2'],r['r2p'],r['lam'],ck['lam_min_scaled'],r['xmax'],ck['X_over_rho_light_max']))
        for (xs,rl,rr,cond,clin,cref,c1l,c1r,xl) in r['ifc']:
            print("   界面 x=%.3f ρ_ℓ=%g ρ_r=%g：x_ℓ/ρ_r−x_r/ρ_ℓ=%.5f（1/12=%.5f）｜c_lin=%.5f（(ρ_r−ρ_ℓ)/24=%.5f）｜1ᵀC_ℓ1=%.1e・1ᵀC_r1=%.1e"%(xs,rl,rr,cond,1/12,clin,cref,c1l,c1r))
