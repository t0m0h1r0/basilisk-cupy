# 恒等式の条件を満たす N_s が、局所（対ごとの流束：両端に等しく逆の寄与）の形で作れるか：周期 1 次元の三重対角の質量（連鎖）
import numpy as np
rng=np.random.default_rng(5)
n=14; one=np.ones(n)
def ring(vals_d,vals_o):
    M=np.diag(vals_d)
    for i in range(n): j=(i+1)%n; M[i,j]+=vals_o[i]; M[j,i]+=vals_o[i]
    return M
M0=ring(2+0.3*rng.random(n),0.4*rng.random(n))          # diag dominant -> SPD
dM=ring(0.1*rng.normal(size=n),0.05*rng.normal(size=n)); dM-= (one@dM@one)/(n*n)*np.ones((n,n))*0   # total-mass: fix via diag
dM[np.arange(n),np.arange(n)]-= (one@dM@one)/n               # now 1^T dM 1 = 0
M1=M0+dM; print("M0,M1 SPD",np.linalg.eigvalsh(M0).min()>0,np.linalg.eigvalsh(M1).min()>0,"1^T dM 1 = %.1e"%(one@dM@one))
dt=0.3; w=-(dM@one)/(2*dt)
# edges e=(i,i+1); flow gamma_e with (div gamma)_i = gamma_{e=i} - gamma_{e=i-1} = w_i  (tail=i, head=i+1)
g=np.zeros(n); g[0]=0.0
for i in range(1,n): g[i]=g[i-1]+w[i]        # gamma_i = gamma_{i-1} + w_i ; consistency needs sum w =0
print("ring closure |gamma_0-(gamma_{n-1}+w_0)| = %.1e"%abs(g[0]-(g[n-1]+w[0])))
Ns=np.zeros((n,n))
for e in range(n):
    a=e; b=(e+1)%n; dMab=dM[a,b]
    alpha=g[e]+dMab/(2*dt); beta=g[e]-dMab/(2*dt)
    # pair flux phi = alpha*u_a + beta*u_b : +phi to row a, -phi to row b
    Ns[a,a]+=alpha; Ns[a,b]+=beta; Ns[b,a]-=alpha; Ns[b,b]-=beta
print("pair-flux N_s: sym part - (-dM/(2dt)) = %.1e ; 1^T N_s = %.1e ; N_s 1 + dM 1/dt = %.1e"%(np.abs((Ns+Ns.T)/2+dM/(2*dt)).max(),np.abs(one@Ns).max(),np.abs(Ns@one+dM@one/dt).max()))
def sqrtm(M):
    w_,V=np.linalg.eigh(M); return (V*np.sqrt(w_))@V.T
S0,S1=sqrtm(M0),sqrtm(M1); A=(S0+S1)/2; Ai=np.linalg.inv(A)
D=np.zeros((n-1,n)); 
for i in range(n-1): D[i,i]=1; D[i,i+1]=-1                      # D 1 = 0
m=n-1
def step(u0):
    C=Ai@S1/2; c0=Ai@S0@u0/2
    Mat=np.block([[M1+dt*Ns@C,dt*D.T],[D@C,np.zeros((m,m))]]); rhs=np.concatenate([M0@u0-dt*Ns@c0,-D@c0])
    sol=np.linalg.lstsq(Mat,rhs,rcond=None)[0]; return sol[:n],sol[n:]
u0=rng.normal(size=n); u1,p=step(u0); print("energy change %.1e (E0=%.2f)"%(0.5*u1@M1@u1-0.5*u0@M0@u0,0.5*u0@M0@u0))
uc=2.5*one; u1c,pc=step(uc); print("uniform velocity err %.1e"%np.abs(u1c-uc).max())
print("momentum sum %.1e"%abs(one@M1@u1-one@M0@u0))
