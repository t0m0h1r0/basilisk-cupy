# C の独立の確かめ：#518 132.4 節 (a) の式 e1 = Π_{M1}[M1^{-1} T d]、Π = I - M1^{-1}D^T (D M1^{-1} D^T)^{-1} D
import numpy as np
rng=np.random.default_rng(5)
n,m=12,4
M1=np.diag(rng.uniform(0.2,5,n)); Mi=np.linalg.inv(M1); D=rng.normal(size=(m,n)); T=rng.normal(size=(n,n)); d=rng.normal(size=n)
S=np.linalg.inv(np.matmul(D,np.matmul(Mi,D.T)))
Pi=np.eye(n)-np.matmul(Mi,np.matmul(D.T,np.matmul(S,D)))
print("冪等 %.1e ，M1 で自己随伴 %.1e ，D を零に %.1e"%(np.abs(np.matmul(Pi,Pi)-Pi).max(),np.abs(np.matmul(M1,Pi)-np.matmul(M1,Pi).T).max(),np.abs(np.matmul(D,Pi)).max()))
# 終わりの値：u1* = M1^{-1}(b - T w - D^T p)，D u1 = 0 を満たす p を解く。w -> w+d の摂動の応答が -Π[M1^{-1} T d] か
b=rng.normal(size=n); w=rng.normal(size=n)
def end(w):
    rhs=b-np.matmul(T,w); y=np.matmul(Mi,rhs); p=np.linalg.solve(np.matmul(D,np.matmul(Mi,D.T)),np.matmul(D,y)); return np.matmul(Mi,rhs-np.matmul(D.T,p))
e=end(w+d)-end(w)
print("端の値の摂動 − (−Π M1^{-1} T d) の差 %.1e"%np.abs(e+np.matmul(Pi,np.matmul(Mi,np.matmul(T,d)))).max())
