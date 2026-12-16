# R2 (b)：ライブラリの CCD（1 階の演算子 D1）の、壁の閉じ方つきの固有値：物理の枝と、局在のモード（物理の枝から外れた固有値）の有無
import numpy as np, sys, os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
from basilisk_cupy.discretization.ccd import ccd_matrices
for kind in ("dirichlet","neumann","extrapolate"):
    for n in (32,64):
        h=1.0/n
        D1=ccd_matrices(n,h,kind,kind)[0]
        ev=np.linalg.eigvals(-D1)       # u̇=−D1 u（U=1）
        # 物理の枝：−iκ_mod/h の近く。ここでは実部の最大・虚部が格子の許す範囲を超える固有値を数える
        print("%s n=%d：Re(λ) の最大=%+.3e・Re の最小=%+.3e・|λ|h の最大=%.3f・実部が +1e-9 を超える固有値の数=%d"%(kind,n,ev.real.max(),ev.real.min(),np.abs(ev).max()*h,(ev.real>1e-9).sum()))
