# D の順 182.5：「窓の中の指数」と「窓の外との結合」を別の因子に分けた L₂ G L₁ の、対称（時間の中点）な分け方の誤差の 1 次の項（2 行の計算）の独立の確かめと、分け方に依らない妨げか。
# (1) 代数：f=τ^{-1/2}、Ω_L1=∫_0^{sΔ}fα、Ω_L2=∫_{sΔ}^{Δ}fα、Ω_G=∫_0^Δ fρ。積 e^{Ω_L2}e^{Ω_G}e^{Ω_L1} と厳密な e^{∫f(α+ρ)}（f が共通なので交換する）の差の、Δ への冪（s=1/2 と s=1/4）。
# (2) C の拘束なし模型（s35）での L₂GL₁：窓＝質量が変わる制御体積±w の生成子の塊。分ける時刻 s＝時間の中点／生成子の重みの半分点。
import numpy as np, math, sys
import scipy.linalg as sla
rng=np.random.default_rng(2)
def skew(n):
    a=rng.normal(size=(n,n)); return a-a.T
al=skew(5); rh=skew(5)
def err(D,s):
    Ol1=2*math.sqrt(s*D)*al; Ol2=2*(math.sqrt(D)-math.sqrt(s*D))*al; Og=2*math.sqrt(D)*rh
    P=np.matmul(sla.expm(Ol2),np.matmul(sla.expm(Og),sla.expm(Ol1)))
    return np.linalg.norm(P-sla.expm(2*math.sqrt(D)*(al+rh)),2)
print("(1) 代数：Δ=1e-2・1e-3・1e-4 での積と厳密な指数の差（2 ノルム）と、D の式 2(1−√2)Δ‖[α,ρ]‖")
comm=np.linalg.norm(np.matmul(al,rh)-np.matmul(rh,al),2)
for s in (0.5,0.25):
    e=[err(D,s) for D in (1e-2,1e-3,1e-4)]
    sl=[math.log(e[i]/e[i+1])/math.log(10) for i in range(2)]
    print("  s=%.2f：誤差 %s、Δ の冪（傾き）%s、s=1/2 の D の式の値 %s"%(s,["%.2e"%x for x in e],["%.2f"%x for x in sl],["%.2e"%(2*(math.sqrt(2)-1)*D*comm) for D in (1e-2,1e-3,1e-4)]))
# (1') 重み w=∫f=2√Δ の変数で見た合成の次数：Strang（s=1/4 に相当）と 4 次の Yoshida の合成（各因子の重みの割合を、累積の重みが決める時刻で実現できる）
def strang(w,X,Y): return np.matmul(sla.expm(w/2*X),np.matmul(sla.expm(w*Y),sla.expm(w/2*X)))
def yoshida(w,X,Y):
    g1=1/(2-2**(1/3)); g0=1-2*g1
    return np.matmul(strang(g1*w,X,Y),np.matmul(strang(g0*w,X,Y),strang(g1*w,X,Y)))
print("(1') 合成の誤差（Δ=1e-2・1e-3・1e-4）と Δ の冪：")
for name,fn in (("対称（Strang：重みの半分で分ける）",strang),("4 次の Yoshida 合成",yoshida)):
    e=[np.linalg.norm(fn(2*math.sqrt(D),al,rh)-sla.expm(2*math.sqrt(D)*(al+rh)),2) for D in (1e-2,1e-3,1e-4)]
    sl=[math.log(e[i]/e[i+1])/math.log(10) for i in range(2)]
    print("  %s：誤差 %s、傾き %s（理論 Strang 1.5、Yoshida 2.5）"%(name,["%.2e"%x for x in e],["%.2f"%x for x in sl]))
