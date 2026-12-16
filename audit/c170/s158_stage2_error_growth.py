# T4 のレビュー：段階 2（線形の模型）の独立の再実装（s122/s123）で、界面の点 X1 の誤差と全体の L∞ の時間発展（t=1/16〜1/8：通過 n=4〜16・N=64）：コヒーレントか √n か
import numpy as np, sys
sys.path.insert(0,'.')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import s123_stage2_arrays as S
N=int(sys.argv[1]); r=float(sys.argv[2]); phi,psi=0.13,0.41
ts=tuple(round(0.125*k/8,6) for k in range(1,9))
o=S.run(N,r,phi,psi,times=ts)
h=1.0/N
print("N=%d r=%g φ=%.2f：t, n(通過回数≈t N), 全体の L∞, X1 の点の誤差(符号つき), 最大の点の種別"%(N,r,phi))
rows=[]
for t in ts:
    linf,typ,l2,x,e,types=o[t]
    X1=(0.25+phi*h+t)%1.0
    i=int(np.argmin([abs((xx-X1+.5)%1-.5) if tt=='i' else 9 for xx,tt in zip(x,types)]))
    rows.append((t,t*N,linf,e[i],typ))
    print("  t=%.4f n=%.1f L∞=%.3e e(X1)=%+.3e %s"%(t,t*N,linf,e[i],typ))
a=np.array([(r_[0],r_[2]) for r_ in rows]); p=np.polyfit(np.log(a[:,0]),np.log(a[:,1]),1)[0]
print("L∞ ∝ t^%.2f（t=1/64〜1/8）：コヒーレントなら 1・√n なら 0.5"%p)
