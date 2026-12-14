import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
sys.path.insert(0, sys.argv.pop(1))   # 第1引数：PR 630 の木
from prototypes.mac_v3 import band_a1 as A1, band_c1 as BC
cap={}
orig=A1.solve_balanced
def spy(K,R):
    cap['K']=sp.csc_matrix(K); cap['R']=R.copy(); return orig(K,R)
A1.solve_balanced=spy
N=int(sys.argv[1]); q=int(sys.argv[2])
B=BC.Band(N,1e3,BC.A23,0.25)
u=BC.init_pert(B,'L') if True else None
A1.step_ploc_w(B,0,u,np.linspace(0,1,q+1))
K,R=cap['K'],cap['R']; n=K.shape[0]
print('rows',n,'nnz',K.nnz)
# block layout: need sizes; recompute
from prototypes.mac_v3 import band_c2 as B2
S=B2.Sub(B,1,A1.W_BAND); rows=S.band_cells(0); nb=int(rows.sum()); D=B.D; no=int((~rows).sum())-1; nz=u.shape[0]
sizes=[nz,no]+[nz,nb,nz,nb]*q
off=np.cumsum([0]+sizes)
print('nz,nb,no',nz,nb,no,'sum',off[-1])
Rc=R if R.ndim==1 else R.reshape(R.shape[0],-1)[:,0]
x=sl.spsolve(K,R if R.ndim==1 else Rc)
# eliminate V,U entries whose column support is "pointwise": faces with zero in DB^T row (not touched by band multipliers)
DB=D[rows]; touched=np.asarray(abs(DB).sum(axis=0)).ravel()>0     # nz-vector
free=~touched
idx=[]
for j in range(q):
    b=off[2+4*j]; idx.append(b+np.where(free)[0])        # V(j)
    b=off[4+4*j]; idx.append(b+np.where(free)[0])        # U(j)
E=np.concatenate(idx); Rest=np.setdiff1d(np.arange(n),E)
print('eliminated',len(E),'remaining',len(Rest))
Aee=K[E][:,E]; Aer=K[E][:,Rest]; Are=K[Rest][:,E]; Arr=K[Rest][:,Rest]
# is Aee block diagonal-by-cell (pointwise)? count off-cell couplings
lu=sl.splu(Aee.tocsc()); print('LU nnz Aee',lu.L.nnz+lu.U.nnz,'Aee nnz',Aee.nnz)
Aerc=Aer.tocsc(); parts=[]
for c0 in range(0,Aerc.shape[1],500):
    Yc=lu.solve(Aerc[:,c0:c0+500].toarray()); Yc[abs(Yc)<1e-300]=0; parts.append(sp.csc_matrix(Yc))
Y=sp.hstack(parts,format='csc'); print('Y nnz',Y.nnz)
Sch=(Arr-mm(Are,Y)).tocsc()
print('reduced rows',Sch.shape[0],'nnz',Sch.nnz)
luS=sl.splu(Sch); print('LU nnz reduced',luS.L.nnz+luS.U.nnz)
luF=sl.splu(K); print('LU nnz full',luF.L.nnz+luF.U.nnz)
rhs=Rc
xr=luS.solve(rhs[Rest]-mm(Are,lu.solve(rhs[E])))
xe=lu.solve(rhs[E]-mm(Aer,xr))
xx=np.zeros(n); xx[Rest]=xr; xx[E]=xe
print('rel diff to direct',np.linalg.norm(xx-x)/np.linalg.norm(x), 'resid',np.linalg.norm(mm(K,xx)-rhs)/np.linalg.norm(rhs))
