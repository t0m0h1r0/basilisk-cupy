# ユーザーの恒等式（非対角・非可換の対称正定値の質量でのエネルギーの等式）の独立の検算。代数は手で導いた物と数値で照合。
import numpy as np
rng=np.random.default_rng(11)
def spd(n,scale=1.0):
    a=rng.normal(size=(n,n)); return a@a.T/n*scale+0.5*np.eye(n)*scale
def sqrtm(M):
    w,V=np.linalg.eigh(M); return (V*np.sqrt(w))@V.T
n=12
M0=spd(n); 
dM=rng.normal(size=(n,n)); dM=0.1*(dM+dM.T)/2
one=np.ones(n)
# make 1^T dM 1 = 0 (total mass conserved)
dM-= (one@dM@one)/(n*n)*np.ones((n,n))
M1=M0+dM
print("M1 SPD:",np.linalg.eigvalsh(M1).min()>0,"commutator norm |M0M1-M1M0| = %.3f"%np.linalg.norm(M0@M1-M1@M0),"offdiag fraction %.2f"%(np.linalg.norm(M0-np.diag(np.diag(M0)))/np.linalg.norm(M0)))
S0,S1=sqrtm(M0),sqrtm(M1); A=(S0+S1)/2; dS=S1-S0
u0=rng.normal(size=n); u1=rng.normal(size=n)
g0,g1=S0@u0,S1@u1; q0,q1=M0@u0,M1@u1; gb=(g0+g1)/2; ub=np.linalg.solve(A,gb)
print("check dq = A dg + dS gbar : %.2e"%np.abs((q1-q0)-(A@(g1-g0)+dS@gb)).max())
print("check dS A + A dS = M1-M0 : %.2e"%np.abs(dS@A+A@dS-(M1-M0)).max())
dE=0.5*(g1@g1-g0@g0); print("check dE = ub.dq - ub.dM.ub/2 : %.2e"%abs(dE-(ub@(q1-q0)-ub@(M1-M0)@ub/2)))
# scheme: Ns = K - dM/(2dt), K skew with K 1 = -dM 1/(2 dt)
dt=0.37
w=-(dM@one)/(2*dt); Kc=(np.outer(w,one)-np.outer(one,w))/n
Kr=rng.normal(size=(n,n)); Kr=Kr-Kr.T; Kr-=np.outer(Kr@one,one)/n; Kr=Kr-Kr.T*0   # remove part so that Kr 1 != 0 maybe; fix: project
# make Kr skew with Kr 1 = 0:  P Kr P, P=I-11^T/n
P=np.eye(n)-np.outer(one,one)/n; Kr=P@(Kr-Kr.T)/2@P
K=Kc+Kr; print("K skew: %.1e  K1 + dM1/(2dt): %.1e"%(np.abs(K+K.T).max(),np.abs(K@one+(dM@one)/(2*dt)).max()))
Ns=K-dM/(2*dt)
m=4; D=rng.normal(size=(m,n)); D-=np.outer(D@one,one)/n          # D 1 = 0
def step(u0,Ns,Dm):
    # unknown u1,p. ub = A^{-1}(S0 u0+S1 u1)/2 =: Cu1 + c0
    Ai=np.linalg.inv(A); C=Ai@S1/2; c0=Ai@S0@u0/2
    Mat=np.block([[M1+dt*Ns@C, dt*Dm.T],[Dm@C, np.zeros((m,m))]])
    rhs=np.concatenate([M0@u0-dt*Ns@c0, -Dm@c0])
    sol=np.linalg.solve(Mat,rhs); u1=sol[:n]; p=sol[n:]
    return u1,p,C@u1+c0
u0=rng.normal(size=n); u1,p,ub=step(u0,Ns,D)
E0=0.5*u0@M0@u0; E1=0.5*u1@M1@u1
print("energy: E1-E0 = %.2e (E0=%.3f)"%(E1-E0,E0),"| D ubar = %.1e"%np.abs(D@ub).max())
print("momentum sum 1^T q: %.2e"%abs(one@M1@u1-one@M0@u0))
uc=3.7*one; u1c,pc,_=step(uc,Ns,D); print("uniform velocity: max|u1-c| %.2e  max|p| %.2e"%(np.abs(u1c-uc).max(),np.abs(pc).max()))
# violate sym condition: Ns' = K (drop -dM/(2dt))
u1b,pb,ubb=step(u0,K,D); print("sym condition violated (Ns=K): energy change %.2e"%(0.5*u1b@M1@u1b-E0))
# violate K1: Ns'=Kr - dM/(2dt)
u1c2,pc2,_=step(uc,Kr-dM/(2*dt),D); print("K1 condition dropped: uniform velocity error %.2e"%np.abs(u1c2-uc).max())
# uniqueness: smallest singular value of the saddle matrix
Ai=np.linalg.inv(A); C=Ai@S1/2
Mat=np.block([[M1+dt*Ns@C, dt*D.T],[D@C, np.zeros((m,m))]]); print("saddle matrix smallest singular value %.3e (cond %.1e)"%(np.linalg.svd(Mat,compute_uv=False).min(),np.linalg.cond(Mat)))
# symmetric part of reduced matrix B=2A^2+dS A+dt Ns : should be 2A^2
B=2*A@A+dS@A+dt*Ns; print("sym(B)-2A^2: %.1e"%np.abs((B+B.T)/2-2*A@A).max())
# locality: K from Kc is dense; sparsity of dM vs required sym(Ns)
print("required sym(Ns) has the sparsity of dM (offdiag nonzero count %d of %d)"%(np.count_nonzero(np.abs(dM-np.diag(np.diag(dM)))>1e-14),n*n-n))
