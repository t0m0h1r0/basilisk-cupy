import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
sys.path.insert(0, sys.argv.pop(1))   # 第1引数：PR 630 の木
from prototypes.mac_v3 import band_a1 as A1, band_c1 as BC, band_c2 as B2
cap={}
orig=A1.solve_balanced
def spy(K,R): cap['K']=sp.csc_matrix(K); return orig(K,R)
A1.solve_balanced=spy
N=int(sys.argv[1])
for q in map(int,sys.argv[2:]):
    B=BC.Band(N,1e3,BC.A23,0.25); u=BC.init_pert(B,'L')
    A1.step_ploc_w(B,0,u,np.linspace(0,1,q+1)); K=cap['K']
    rows=B2.Sub(B,1,A1.W_BAND).band_cells(0); nb=int(rows.sum())
    touched=int((np.asarray(abs(B.D[rows]).sum(axis=0)).ravel()>0).sum())
    lu=sl.splu(K); L=lu.L.nnz+lu.U.nnz
    print(N,q,'rows',K.shape[0],'nb',nb,'fb',touched,'LU',L,'LU/(q^2 fb^2)',L/(q*q*touched**2),flush=True)
