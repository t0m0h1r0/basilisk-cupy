"""S-Q3′ の CCD の読みでの P-11（X=0：無い）・P-12（X＋0 次のモーメントの弱い形：在る）の階数の語を、**自前の組み立て**で（#640：D 7722035132、B 7722052379 の 2 節 (1)）。
方式の名：(ii)（発散は MAC の積分の形）・読みの中は CCD（内部の 2 行はライブラリ）：持ち上げた変数の上の読み・連立を拘束として保つ形。D の台本・表は開かず、D の文書の記述（5 節の終わり・6 節）と、自前の随伴の導出（s97：μ¹=−p′/15・μ²=−p/18）だけから。
組み立て：界面 1 つ（無限に長い左右の相。遠い端は切る）。相の自由度：トレース λ・切られた部分・純相の節点 1..K（持ち上げた z¹・z²）。端の節点 1 の CCD の 2 行（Cv：値 5 つ〔λ・切られた部分・節点 1〜3〕・Cz：z 4 つ〔節点 1・2〕）と、端から 4 本の読みの行（W：値の窓 7・Wz：z 8）が未知。内部は固定（CCD の 2 行・読み v+z²/24）。
計量 𝓜=diag(ρ vol)+ρ_α C_α（窓の上の対称）+X（片方が λ の成分）。条件（全て未知について線形）：(i) 端の CCD の行が定数と 1 次のジェットを消す・(ii) 読みの行が 1 次までのジェットで厳密（J1・J3）・(iii) 随伴の z の列の式（μ を端の行まで多項式の解に置く）・(iv) (J2)(J2′)。階数＝厳密な有理数。"""
import sympy as sp, itertools, sys
R=sp.Rational
def build(rho_r,th,mode,corr=1):
    rho={'l':R(1),'r':R(rho_r)}; K=12; thw={'l':R(th),'r':1-R(th)}
    vol=lambda a,j: thw[a] if j==0 else R(1)
    def pos(a,j):
        sg=-1 if a=='l' else 1
        return sg*(thw[a]/2) if j==0 else sg*(thw[a]+R(1,2)+(j-1))
    def sval(a,j): return R(0) if j==-1 else pos(a,j)       # 値の自由度の位置（λ は 0）
    syms=[]
    def new(n): s=sp.Symbol(n); syms.append(s); return s
    win=[-1,0,1,2,3,4,5]
    Cv={};Cz={};W={};Wz={};Cb={};X={}
    for a in 'lr':
        for comp in (1,2):
            for c in [-1,0,1,2,3]: Cv[(a,comp,c)]=new('Cv_%s%d_%d'%(a,comp,c))
            for k in (1,2):
                for cc in (1,2): Cz[(a,comp,k,cc)]=new('Cz_%s%d_%d%d'%(a,comp,k,cc))
        for j in range(0,4):
            for c in win: W[(a,j,c)]=new('W_%s%d_%d'%(a,j,c))
            for k in range(1,5):
                for cc in (1,2): Wz[(a,j,k,cc)]=new('Wz_%s%d_%d%d'%(a,j,k,cc))
        for x,y in itertools.combinations_with_replacement(range(len(win)),2): Cb[(a,win[x],win[y])]=new('C_%s%d_%d'%(a,win[x],win[y]))
    if mode!='P11':
        for cl in win:
            for cr in win:
                if cl==-1 or cr==-1: X[(cl,cr)]=new('X_%d_%d'%(cl,cr))
    eqs=[]; marks=[]
    dr={'l':-1,'r':1}   # 節点の番号が増える向き ＝ 界面から遠ざかる向き：l の相は座標 s が減る向き（CCD の行は番号の向きで書く）
    # ---- 随伴・多項式の μ ----
    # 試す圧力 p：'one'（p=1）・'rs'（p=ρ_α s、s はその行の位置）。節点 k の値 p_k・傾き p′（セルあたり）
    def pk(a,tag,j): return R(1) if tag=='one' else rho[a]*pos(a,j)
    def pslope(a,tag): return R(0) if tag=='one' else rho[a]*dr[a]       # 位置は右向きに増える：傾き = ρ_α·1
    def mu(a,tag,k):   # 節点 k の (μ¹,μ²)
        return (-pslope(a,tag)/15*corr, -pk(a,tag,k)/18*corr)
    # ---- 条件 (i)(ii)：ジェットの厳密性 ----
    for a in 'lr':
        for comp in (1,2):
            eqs.append(sum(Cv[(a,comp,c)] for c in [-1,0,1,2,3]))                                              # v=1
            eqs.append(sum(Cv[(a,comp,c)]*sval(a,c) for c in [-1,0,1,2,3])+dr[a]*sum(Cz[(a,comp,k,1)] for k in (1,2)))  # v=s, z¹=番号の向きの傾き
        for j in range(0,4):
            eqs.append(sum(W[(a,j,c)] for c in win)-vol(a,j))
            eqs.append(sum(W[(a,j,c)]*sval(a,c) for c in win)+dr[a]*sum(Wz[(a,j,k,1)] for k in range(1,5))-vol(a,j)*pos(a,j))
    # ---- 係数の表（CCD の行・読み）----
    def Arow(a,k,comp):   # 節点 k の CCD 行 comp の z 係数：{(k',cc):coef}。k=1 は未知
        if k==1: return {(kk,cc):Cz[(a,comp,kk,cc)] for kk in (1,2) for cc in (1,2)}
        if comp==1: return {(k,1):R(1),(k-1,1):R(7,16),(k+1,1):R(7,16),(k+1,2):R(-1,16),(k-1,2):R(1,16)}
        return {(k,2):R(1),(k-1,2):R(-1,8),(k+1,2):R(-1,8),(k+1,1):R(9,8),(k-1,1):R(-9,8)}
    def Brow(a,k,comp):   # 値の係数
        if k==1: return {c:Cv[(a,comp,c)] for c in [-1,0,1,2,3]}
        if comp==1: return {k+1:R(-15,16),k-1:R(15,16)}
        return {k+1:R(-3),k:R(6),k-1:R(-3)}
    def readW(a,j): return {c:W[(a,j,c)] for c in win} if j<=3 else {j:R(1)}
    def readZ(a,j): return {(k,cc):Wz[(a,j,k,cc)] for k in range(1,5) for cc in (1,2)} if j<=3 else {(j,2):R(1,24)*corr}
    tags=('one','rs')
    Kmax=8
    marks.append(('jet',len(eqs)))
    # ---- 条件 (iii)：随伴の z の列の式 ----
    for a in 'lr':
        for tag in tags:
            for k in range(1,Kmax+1):
                for cc in (1,2):
                    e=0
                    for kp in (k-1,k,k+1):
                        if kp<1: continue
                        for comp in (1,2):
                            m=mu(a,tag,kp)[comp-1]; ar=Arow(a,kp,comp); e+=m*ar.get((k,cc),0)
                    for j in range(0,Kmax+3):
                        e+=pk(a,tag,j)*readZ(a,j).get((k,cc),0)
                    eqs.append(e)
    marks.append(('zadj',len(eqs)))
    # ---- 計量 ----
    M={}
    def addM(a,c,b,d,e): 
        key=((a,c),(b,d)); key2=((b,d),(a,c))
        M[key]=M.get(key,0)+e
        if key!=key2: M[key2]=M.get(key2,0)+e
    for a in 'lr':
        for j in range(0,K+1): addM(a,j,a,j,rho[a]*vol(a,j))
        for (aa,c1,c2),s in Cb.items():
            if aa==a: addM(a,c1,a,c2,rho[a]*s)
    for (cl,cr),s in X.items(): addM('l',cl,'r',cr,s)
    # ---- 条件 (iv)：(J2)(J2′)：W̃ᵀp = R_vᵀp + B_vᵀμ の値の列 ----
    for a in 'lr':
        for tag in tags:
            for c in range(-1,Kmax+1):
                lhs=0
                for j in range(0,Kmax+3): lhs+=pk(a,tag,j)*readW(a,j).get(c,0)
                for kp in range(1,Kmax+3):
                    for comp in (1,2):
                        m=mu(a,tag,kp)[comp-1]; lhs+=m*Brow(a,kp,comp).get(c,0)
                # 右辺：M (1/ρ)（tag=one）・M s（tag=rs）
                rhs=0
                for (key,e) in M.items():
                    if key[0]==(a,c):
                        (b,d)=key[1]; tv=(1/rho[b]) if tag=='one' else sval(b,d)
                        rhs+=e*tv
                eqs.append(lhs-rhs)
    marks.append(('J2J2p',len(eqs)))
    # ---- 追加の組 ----
    if mode in ('P12','P18','P12a'):
        for a in 'lr':
            S=0
            for (aa,c1,c2),s in Cb.items():
                if aa==a: S+=s*(1 if c1==c2 else 2)
            eqs.append(S)
        if mode!='P12b': eqs.append(sum(X.values()))
    if mode=='P18':
        for cl in win: eqs.append(sum(s for (a,b),s in X.items() if a==cl))
        for cr in win: eqs.append(sum(s for (a,b),s in X.items() if b==cr))
    eqs=[sp.expand(e) for e in eqs]
    A,b=sp.linear_eq_to_matrix(eqs,syms)
    global MARKS,TAGS
    MARKS=marks
    return len(syms),A,b
def verdict(rho_r,th,mode,corr=1):
    n,A,b=build(rho_r,th,mode,corr); ra=A.rank(); rab=A.row_join(b).rank(); return n,A.shape[0],ra,rab
if __name__=='__main__':
    th=R(sys.argv[1])
    for rho_r in (1,10):
        n,ne,ra,rab=verdict(rho_r,th,'P11',corr=0); print('T-c1（補正なし・X=0）ρ_r=%d：階数 %d・右辺つき %d → %s'%(rho_r,ra,rab,'在る' if ra==rab else '無い'),flush=True)
    for mode in ('P11','P12','P18'):
        for rho_r in (1,10,1000):
            n,ne,ra,rab=verdict(rho_r,th,mode)
            print("%s ρ_r=%d θ=%s：未知 %d・式 %d・階数 %d・右辺つき %d → %s"%(mode,rho_r,th,n,ne,ra,rab,"在る" if ra==rab else "無い"),flush=True)
