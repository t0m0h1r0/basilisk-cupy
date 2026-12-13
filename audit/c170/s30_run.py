import numpy as np, math, sys, json
import s30_integral_force as S
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr, surface as Sf
import warnings; warnings.simplefilter("ignore")
R=0.2; ratio=float(sys.argv[1]); Ns=[int(x) for x in sys.argv[2].split(",")]
OFF=[(0,0),(0.1,0),(0.25,0),(0.5,0),(0.5,0.5),(0.37,0.21),(0.83,0.61)]
res={}
for n in Ns:
    g=Grid3(n,True,True,rho=(1.0,1.0/ratio)); h=1.0/n; rows=[]
    for (ox,oy) in OFF:
        cx,cy=0.5+ox*h+1e-9,0.5+oy*h+1e-9              # 1e-9：格子線への接触（接線）を避ける
        f=S.fractions(n,cx,cy,R); V=h*h
        Fi=S.integral_force(n,cx,cy,R)
        a_int=Gr.residual_acceleration(g,f,*Fi)
        sumF=max(abs(Fi[0].sum()*V),abs(Fi[1].sum()*V))
        a_ex=Gr.residual_acceleration(g,f,*Sf.tension_force(g,f,1.0,"exact",kappa=1.0/R))
        try: a_hf=Gr.residual_acceleration(g,f,*Sf.tension_force(g,f,1.0,"hf"))
        except Exception as e: a_hf=float('nan')
        rows.append((a_int,a_ex,a_hf,sumF))
    r=np.array(rows); res[n]=r
    print("ratio %g N=%3d  a_perp 最大/平均  積分型 %.3e/%.3e  CSF厳密 %.1e  CSF高さ関数 %.3e/%.3e  力の総和 %.1e"%(ratio,n,r[:,0].max(),r[:,0].mean(),r[:,1].max(),np.nanmax(r[:,2]),np.nanmean(r[:,2]),r[:,3].max()),flush=True)
ns=sorted(res)
def order(col):
    y=np.log([res[n][:,col].max() for n in ns]); x=np.log([1.0/n for n in ns]); return np.polyfit(x,y,1)[0]
print("ratio %g 次数（最大の a_⊥ の傾き）積分型 %.2f  CSF高さ関数 %.2f"%(ratio,order(0),order(2)))
print("ratio %g 位置の振れ（offset 7 つの最大÷最小）積分型 %s"%(ratio,["%.2f"%(res[n][:,0].max()/res[n][:,0].min()) for n in ns]))
json.dump({str(n):res[n].tolist() for n in ns},open("/tmp/s30_ratio%g.json"%ratio,"w"))
