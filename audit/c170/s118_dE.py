import sympy as sp
X,rA,rB=sp.symbols('X rA rB',positive=True)
u=sp.symbols('u1:5'); tau=sp.symbols('tau')
def E(pts,vals,rhos,cut):
    # 区間ごと：切られた区間は積分の型 ρℓ(a²+ab+b²)/3 ・ほかは集中 ρℓ(a²+b²)/2 ； E=½Σ
    s=0
    for i,r in enumerate(rhos):
        l=pts[i+1]-pts[i];a,b=vals[i],vals[i+1]
        s+= r*l*(a*a+a*b+b*b)/3 if i in cut else r*l*(a*a+b*b)/2
    return s/2
u1,u2,u3,u4=u
Eb=E([-1,0,X,1,2],[u1,u2,tau,u3,u4],[rA,rA,rB,rB],{1,2})
Ea=E([-1,X,0,1,2],[u1,tau,u2,u3,u4],[rA,rB,rB,rB],{0,1})
# 通過 X→0：前は X→0+ ・後は X→0−（区間の長さは |..|）。後の区間 [-1,X]=1+X ・[X,0]=-X → 長さを絶対値で
Ea=E([-1,X,0,1,2],[u1,tau,u2,u3,u4],[rA,rB,rB,rB],{0,1})
Ea=Ea.subs(X,-X)  # 後は X<0：X→−X で正の量
# 後の区間 [-1,-X]は長さ1−X？ -> 点 -1,−X? 直接：
def Eaft(x):
    return E([-1,-x,0,1,2],[u1,tau,u2,u3,u4],[rA,rB,rB,rB],{0,1})  # x>0 : 界面は −x
Eb0=sp.limit(Eb,X,0,'+'); Ea0=sp.limit(Eaft(X),X,0,'+')
print("E前−E後 =",sp.factor(sp.simplify(Eb0-Ea0)))
