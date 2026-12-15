"""段階 2・Q3′（#640：D 7721838892、B 7721867730 の 4 節）の自前の確かめ：(1) P-1・P-3・P-7・P-8 の階数の語を、**自分の組み立て**で。方式の名：(ii)（発散は MAC の積分の形・読みの中にだけ高次）の模型：内部の読みは陽な 3 点の差分 I+δ²/24（CCD ではない）。
D の台本は開いていない。組み立て（自前）：界面 1 つ（左の相 ℓ・右の相 r、無限に長い）。相 α の自由度：切られた部分（番号 0）・純相のセル 1..K・トレース λ^α（位置 s=0・体積 0）。切られた部分の幅は θ_ℓ=θ・θ_r=1−θ。
自由な行：各相の 0..3（4 本）：窓の列＝λ^α と 0..5（7 本）。4 以上の行は内部の読み（v_j+(v_{j−1}−2v_j+v_{j+1})/24）。条件：(J1) 行の和＝vol・(J3) W s = vol s・(J2) Wᵀ1 = 𝓜(1/ρ)・(J2′) Wᵀ(ρ s) = 𝓜 s（列ごと・全ての列）。
𝓜 = diag(ρ vol) ⊕ … + ρ_α C_α（相 α の窓の列の上の対称）+ X（ℓ と r の間・少なくとも片方が λ の成分だけ）。解の有無：厳密な有理数の階数（右辺つきとの比較）。"""
import sympy as sp, itertools, sys
R=sp.Rational
def system(rho_r,th,mode,corr=1):
    rho={'l':R(1),'r':R(rho_r)}; K=10
    thw={'l':R(th),'r':1-R(th)}
    def vol(a,j): return thw[a] if j==0 else R(1)
    def pos(a,j):   # 行の位置 s（セルの中心）
        sg=-1 if a=='l' else 1
        return sg*(thw[a]/2) if j==0 else sg*(thw[a]+R(1,2)+(j-1))
    cols=[(a,j) for a in 'lr' for j in range(-1,K+1)]   # j=-1 は λ^a
    def cs(a,j): return R(0) if j==-1 else pos(a,j)
    ci={c:i for i,c in enumerate(cols)}; n=len(cols)
    syms=[]; 
    def new(name): s=sp.Symbol(name); syms.append(s); return s
    # W̃ の行：行 (a,j) j=0..K、読む列
    Wt={}  # (row,col) -> 式
    win=[-1,0,1,2,3,4,5]
    for a in 'lr':
        for j in range(0,K+1):
            if j<=3:
                for c in win: Wt[((a,j),(a,c))]=new('W_%s%d_%d'%(a,j,c))
            else:
                v=vol(a,j)
                Wt[((a,j),(a,j))]=v*(1-corr*R(2,24)); Wt[((a,j),(a,j-1))]=v*corr*R(1,24); 
                if j+1<=K: Wt[((a,j),(a,j+1))]=v*corr*R(1,24)
    # M：対角 ρ vol + ρ C + X
    M={}
    def addM(i,j,e):
        key=(min(i,j),max(i,j)); M[key]=M.get(key,0)+e
    for a in 'lr':
        for j in range(0,K+1): addM(ci[(a,j)],ci[(a,j)],rho[a]*vol(a,j))
    Cs={}
    for a in 'lr':
        wc=[(a,c) for c in win]
        for x,y in itertools.combinations_with_replacement(range(len(wc)),2):
            s=new('C_%s%d_%d'%(a,win[x],win[y])); Cs[(wc[x],wc[y])]=s; addM(ci[wc[x]],ci[wc[y]],rho[a]*s)
    Xs={}
    if mode!='P1':
        for cl in [('l',c) for c in win]:
            for cr in [('r',c) for c in win]:
                if cl[1]==-1 or cr[1]==-1:
                    if mode=='P2' and not (cl[1]==-1 and cr[1]==-1): continue
                    s=new('X_%d_%d'%(win.index(cl[1]),win.index(cr[1]))); Xs[(cl,cr)]=s; addM(ci[cl],ci[cr],s)
    def Mfull(i,j): return M.get((min(i,j),max(i,j)),0)
    rows=[]   # 方程式（= 0）
    rr=[(a,j) for a in 'lr' for j in range(0,K+1)]
    for r in rr:
        a,j=r
        e1=sum(Wt.get((r,c),0) for c in cols)-vol(a,j); e3=sum(Wt.get((r,c),0)*cs(*c) for c in cols)-vol(a,j)*pos(a,j)
        if j<=3: rows+= [e1,e3]
        else: pass
    rhoc=lambda c: rho[c[0]]
    for c in cols:
        if c[1]>K-2: continue          # 遠い端の列は、その先の行を切っているので、方程式に入れない
        i=ci[c]
        lhs1=sum(Wt.get((r,c),0) for r in rr)
        rhs1=sum(Mfull(i,ci[c2])/rhoc(c2) for c2 in cols)
        lhs2=sum(Wt.get((r,c),0)*rho[r[0]]*pos(*r) for r in rr)
        rhs2=sum(Mfull(i,ci[c2])*cs(*c2) for c2 in cols)
        rows+=[sp.expand(lhs1-rhs1),sp.expand(lhs2-rhs2)]
    # 追加の組
    if mode in('P7','P8'):
        c1=sum(Cs.get(((('l',x)),('l',y)),0) for x in win for y in win if (('l',x),('l',y)) in Cs)  # 1ᵀC1 の上三角の寄与は下で厳密に
        for a in 'lr':
            S=0
            for (c1_,c2_),s in Cs.items():
                if c1_[0]==a: S+= s*(1 if c1_==c2_ else 2)
            rows.append(S)
        x0=sum(Xs.values()); rows.append(x0)
    if mode=='P8':
        for cl in [('l',c) for c in win]:
            rows.append(sum(s for (a,b),s in Xs.items() if a==cl))
        for cr in [('r',c) for c in win]:
            rows.append(sum(s for (a,b),s in Xs.items() if b==cr))
    rows=[r for r in rows if r!=0 or True]
    A,b=sp.linear_eq_to_matrix(rows,syms)
    global LAST
    LAST=dict(M=M,ci=ci,cols=cols,rho=rho,vol=vol,Xs=Xs,Cs=Cs,cs=cs,n=n)
    return A,b,syms,rows
def verdict(rho_r,th,mode,corr=1):
    A,b,syms,rows=system(rho_r,th,mode,corr)
    ra=A.rank(); rab=A.row_join(b).rank()
    return len(syms),A.shape[0],ra,rab
if __name__=='__main__':
    th=R(sys.argv[1]); 
    for rho_r in (1,10,1000):
        nu,ne,ra,rab=verdict(rho_r,th,'P1',corr=0); print('T-0（補正なし・X=0）ρ_r=%d：階数 %d・右辺つき %d → %s'%(rho_r,ra,rab,'在る' if ra==rab else '無い'),flush=True)
    for mode in ('P1','P2','P3','P7','P8'):
        for rho_r in (1,10,1000):
            nu,ne,ra,rab=verdict(rho_r,th,mode)
            print("%s ρ_r=%d θ=%s：未知 %d・式 %d・階数 %d・右辺つき %d → %s"%(mode,rho_r,th,nu,ne,ra,rab,"在る" if ra==rab else "無い"),flush=True)
