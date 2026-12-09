# C の独立の確かめ：補題 112-2 の型（流束の差の形＋線ごとの 1 次の面の値で、任意の発散 0 の流束の下でエネルギーが厳密 ⇔ 2 点の平均の定数倍）
import numpy as np
rng=np.random.default_rng(4)
def run(n,offs,nsamp=400):
    K=len(offs)
    rows=[]
    for _ in range(nsamp):
        q=rng.normal(size=(n,n))                        # q[i,j]：x が第 1 添字
        psi=rng.normal(size=(n,n))                      # 頂点 (i+½, j+½)
        Fx=psi-np.roll(psi,1,axis=1)                    # Fx[i,j] = 面 (i+½, j)：ψ[i,j]−ψ[i,j−1]
        Fy=-(psi-np.roll(psi,1,axis=0))                 # Fy[i,j] = 面 (i, j+½)：−(ψ[i,j]−ψ[i−1,j])
        c1,c2=rng.normal(size=2); Fx=Fx+c1; Fy=Fy+c2   # 調和な流束（定数）も足す
        div=(Fx-np.roll(Fx,1,axis=0))+(Fy-np.roll(Fy,1,axis=1)); assert abs(div).max()<1e-12
        dxq=np.roll(q,-1,axis=0)-q                     # δ_f q（x の面 (i+½,j)：q[i+1,j]−q[i,j]）
        dyq=np.roll(q,-1,axis=1)-q
        row=[]
        for k in offs: row.append(np.sum(Fx*np.roll(q,-k,axis=0)*dxq))      # x の面の値 Σ a_k q[i+k,j]
        for k in offs: row.append(np.sum(Fy*np.roll(q,-k,axis=1)*dyq))
        rows.append(row)
    A=np.array(rows); u,s,vt=np.linalg.svd(A)
    null=vt[np.sum(s>1e-9*s[0]):]
    return s,null
for n in (6,7):
    offs=list(range(-2,4))        # 面 i+½ に対して q[i+k]：k = −2..3（幅 6 の固定の重み）
    s,null=run(n,offs)
    print("n=%d：零空間の次元 %d"%(n,len(null)))
    for v in null:
        v=v/np.abs(v).max(); print("   x の重み",np.round(v[:len(offs)],4),"  y の重み",np.round(v[len(offs):],4))
