"""その 150（#640 B 7732600613）：2 次の比較の模型（CCD ではない）を、界面の値を共有して 2 相で繋いだ構造の 4 条件。**自前の定式化**（D を見ない）：
再構築＝節点（u1,u2,u3,u4）と共有の界面の値 τ の上の区分線形（界面 X ∈ (0,1)：θ_A=X・θ_B=1−X。節点は x=−1,0,1,2）。密度は区分一定（x<X で ρ_A・x>X で ρ_B）。
質量 M_ji=∫ρφ_jφ_i（積分の型・非対角）。輸送 u_t + U u_x = 0 を再構築に射影（ガレルキン）：M u̇ + Ẋ N u + U C u = 0、C_ji=∫ρφ_jφ_i′（2 点の差の重み）、N_ji=∫ρφ_j∂_Xφ_i（界面の動く分）。
記号（ρ_A・ρ_B・X は記号のまま）で、(1) 静止の等式 C+Cᵀ ＝ 境界＋界面の項、(2) 行の和 ＝ (A) の重み、(3) 動く界面（Ẋ=U）のエネルギー、(4) 正定値、運動量を確かめる。"""
import sympy as sp
X,rA,rB=sp.symbols('X rho_A rho_B',positive=True); x=sp.symbols('x',real=True)
# 格子点の並び（空間の順）：x1=−1,x2=0,X(τ),x3=1,x4=2。自由度の順：u1,u2,τ,u3,u4
pts=[sp.Integer(-1),sp.Integer(0),X,sp.Integer(1),sp.Integer(2)]
order=[0,1,2,3,4]      # 自由度 k の位置 pts[k]
rho=lambda a,b: rA if b<=X else rB   # 区間 [pts[a],pts[b]]：x<X で ρ_A
def hat(k,xx,piece):   # 区間 piece=(a,b) の上の φ_k（線形）
    a,b=piece; xa,xb=pts[a],pts[b]
    if k==a: return (xb-xx)/(xb-xa)
    if k==b: return (xx-xa)/(xb-xa)
    return 0
pieces=[(0,1),(1,2),(2,3),(3,4)]
def rhoI(p): return rA if p[1]<=2 else rB       # 区間 (0,1)(1,2) は τ=X の左側＝A、(2,3)(3,4) は右側＝B
M=sp.zeros(5,5); C=sp.zeros(5,5); N=sp.zeros(5,5)
for p in pieces:
    a,b=p; r=rhoI(p)
    for j in (a,b):
        for i in (a,b):
            fj=hat(j,x,p); fi=hat(i,x,p)
            M[j,i]+=sp.integrate(r*fj*fi,(x,pts[a],pts[b]))
            C[j,i]+=sp.integrate(r*fj*sp.diff(fi,x),(x,pts[a],pts[b]))
            N[j,i]+=sp.integrate(r*fj*sp.diff(fi,X),(x,pts[a],pts[b]))
M=sp.simplify(M); C=sp.simplify(C); N=sp.simplify(N)
e=lambda k: sp.Matrix([1 if i==k else 0 for i in range(5)])
tau=2
print("(4) M の行の和（2 次の比較の模型の (A) の重み ρ_A(1+θ_A)/2・(ρ_Aθ_A+ρ_Bθ_B)/2・ρ_B(1+θ_B)/2 と比べる）：")
rs=sp.simplify(M*sp.ones(5,1)); print("  行の和 =",[sp.factor(v) for v in rs])
thA,thB=X,1-X
wA=[sp.Rational(1,2)*rA, rA*(1+thA)/2, (rA*thA+rB*thB)/2, rB*(1+thB)/2, sp.Rational(1,2)*rB]   # 端の節点 u1 は区間 [−1,0] の半分だけ ρ_A/2（窓の外の半分は含まない）
print("  差（行の和 − (A) の重み；端の節点 u1・u4 は窓の外の半分を含まない：ρ/2）=",[sp.simplify(a-b) for a,b in zip(rs,wA)])
# (1) 静止の等式：C+Cᵀ = 境界 + 界面の項
S=sp.simplify(C+C.T); B=sp.zeros(5,5); B[4,4]=rB; B[0,0]=-rA; B[tau,tau]=rA-rB
print("(1) C + Cᵀ − (境界 ρ_B e4e4ᵀ − ρ_A e1e1ᵀ + (ρ_A−ρ_B) e_τe_τᵀ) =",sp.simplify(S-B).tolist()==sp.zeros(5,5).tolist())
# (3) 動く界面：dM/dX = N + Nᵀ + (ρ_A−ρ_B) e_τ e_τᵀ
dM=sp.simplify(sp.diff(M,X)); print("(3) dM/dX − (N + Nᵀ + (ρ_A−ρ_B) e_τe_τᵀ) = 0：",sp.simplify(dM-(N+N.T+(rA-rB)*e(tau)*e(tau).T)).tolist()==sp.zeros(5,5).tolist())
# エネルギーの収支：Ė = ½uᵀṀu + uᵀM u̇、M u̇ = −U(C+N)u（Ẋ=U）
U=sp.symbols('U',positive=True); u=sp.Matrix(sp.symbols('u1 u2 tau u3 u4'))
Edot=sp.expand((sp.Rational(1,2)*U*u.T*dM*u + u.T*(-U*(C+N))*u)[0])
bdry=sp.expand((-sp.Rational(1,2)*U*u.T*(B-(rA-rB)*e(tau)*e(tau).T)*u)[0])
print("(3) Ė − (−½U(境界の項：ρ_B u4² − ρ_A u1²)) =",sp.simplify(Edot-bdry))
# 一定の場：(C+N)1 = 0
print("(3) 一定の場が保たれる (C+N)·1 =",sp.simplify((C+N)*sp.ones(5,1)).tolist())
# 運動量：1ᵀM u（=∫ρu_h）の時間変化 d/dt(1ᵀMu) = ½... 
mom=sp.expand((sp.ones(1,5)*M*u)[0]); momdot=sp.expand((sp.ones(1,5)*(sp.diff(M,X)*U*u + M*(-U*M.inv()*(C+N)*u)))[0]) if False else None
print("(運動量) d/dt ∫ρu_h = U·1ᵀ(Ṁ−(C+N))u：",sp.simplify((sp.ones(1,5)*(dM-C-N)*u)[0]),"  ← 境界の項 −U(ρ_B u4 − ρ_A u1) になるか")

# (4) 尺度つきの固有値：D^{-1/2} M D^{-1/2}（D = 行の和＝(A) の重み）は [1/3, 1]（証明：区間ごとの要素の質量の固有値 ρℓ/2・ρℓ/6）。数での確認（閉じた形の行列の走査）
import numpy as np
fM=sp.lambdify((X,rA,rB),M,'numpy'); lo,hi=9,0
for r in (1,1e-3,1e3,1e6):
    for xv in (1e-4,0.01,0.25,0.5,0.75,0.99,1-1e-4):
        for rb in (1.0,1e3,1e6):
            Mn=np.array(fM(xv,r,rb),dtype=float); D=np.diag(np.dot(Mn,np.ones(5)))
            S=np.dot(np.diag(np.diag(D)**-0.5),np.dot(Mn,np.diag(np.diag(D)**-0.5))); w=np.linalg.eigvalsh(S); lo=min(lo,w.min()); hi=max(hi,w.max())
print("(4) 尺度つきの固有値の範囲（ρ_A=1e-3〜1e6・ρ_B=1〜1e6・θ_A=1e-4〜1−1e-4 の走査）：[%.4f, %.4f]（証明の区間 [1/3, 1] = [0.3333, 1]）"%(lo,hi))
