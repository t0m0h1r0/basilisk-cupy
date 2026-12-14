import numpy as np
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
mm=lambda a,b:a.dot(b)
rng=np.random.default_rng(1)
def case(q,m,g,scale):
    # chain: block lower-bidiagonal + cumulative coupling; border g global rows/cols
    blocks=[[None]*q for _ in range(q)]
    for j in range(q):
        D=sp.random(m,m,density=0.05,random_state=rng.integers(1e9))+sp.eye(m)*(4*scale**(j%2))
        blocks[j][j]=D
        if j>0: blocks[j][j-1]=sp.random(m,m,density=0.05,random_state=rng.integers(1e9))
    A=sp.bmat(blocks,format='csc'); n=A.shape[0]
    B=sp.random(n,g,density=0.5,random_state=3).toarray(); C=sp.random(g,n,density=0.5,random_state=4).toarray()
    Dg=np.eye(g)*0.0+0.1*np.eye(g)   # weak (saddle-like) corner
    f=rng.standard_normal(n+g)
    K=sp.bmat([[A,sp.csc_matrix(B)],[sp.csc_matrix(C),sp.csc_matrix(Dg)]],format='csc')
    x=sl.spsolve(K,f); lu=sl.splu(A)
    Y=lu.solve(B); S=Dg-mm(C,Y); z=np.linalg.solve(S,f[n:]-mm(C,lu.solve(f[:n]))); y=lu.solve(f[:n]-mm(B,z))
    xs=np.concatenate([y,z])
    # matrix-free Schur with GMRES
    Sop=sl.LinearOperator((g,g),matvec=lambda v:mm(Dg,v)-mm(C,lu.solve(mm(B,v))))
    zg,info=sl.gmres(Sop,f[n:]-mm(C,lu.solve(f[:n])),rtol=1e-12,restart=g,maxiter=50)
    return np.linalg.norm(x-xs)/np.linalg.norm(x), np.linalg.cond(S), info, np.linalg.norm(zg-z)/np.linalg.norm(z), np.linalg.norm(mm(K,x)-f)/np.linalg.norm(f)
for scale in (1,1e3):
    print(scale,case(10,60,2,scale))
