"""R2 の裏付け（#640 B 7723938256）：中心の差分の局所のエネルギーの流束の定数 c（1 次の場 u=bs で G = ½u_面² − c b²）を、次数 2・4・6・8 で。方式の名：陽な中心差分（CCD ではない）：F8「1/24 は h² の誤差の無い内部に共通」の自前の確かめ。"""
import sympy as sp
def coeffs(p):   # 次数 2p の中心差分の係数 a_k（k=1..p）：D u_i = Σ a_k (u_{i+k} − u_{i−k})
    k=sp.symbols('a1:%d'%(p+1)); eqs=[]
    # 条件：x^{2m−1} に厳密（m=1..p）：Σ 2 a_k k^{2m−1} = (2m−1 の微分 → m=1 のとき 1、他 0)
    A=sp.Matrix([[2*j**(2*m-1) for j in range(1,p+1)] for m in range(1,p+1)]); b=sp.Matrix([1]+[0]*(p-1))
    return list(A.solve(b))
s,bq=sp.symbols('s b')
for p in (1,2,3,4):
    a=coeffs(p)
    u=lambda j: bq*(s+j)           # u_{i+j} = b(s+j)（s = s_i）
    G=0
    for k in range(1,p+1):
        for m in range(0,k): G+=a[k-1]*u(-m)*u(-m+k)
    face=bq*(s+sp.Rational(1,2)); c=sp.simplify(sp.expand(G-face**2/2)/bq**2)
    # 検算：u_i(Du)_i = G(i+½)−G(i−½)
    Gm=G.subs(s,s-1); chk=sp.simplify(sp.expand(G-Gm)-u(0)*sum(a[k-1]*(u(k)-u(-k)) for k in range(1,p+1)))
    print("次数 %d：a=%s｜流束の定数 c = %s｜等式の残り %s"%(2*p,a,-c,chk))
