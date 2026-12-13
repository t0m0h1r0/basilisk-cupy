import numpy as np
rng=np.random.default_rng(3);n=8;idx=lambda i,j:(i%n)*n+(j%n)
# cells (i,j); x-face (i,j) between (i,j),(i+1,j) ; y-face (i,j) between (i,j),(i,j+1)
psi=rng.normal(size=(n,n))                    # stream function at nodes -> divergence-free face fluxes
Fx=np.array([[psi[i,j]-psi[i,(j-1)%n] for j in range(n)] for i in range(n)])    # flux through x-face (i,j)
Fy=np.array([[-(psi[i,j]-psi[(i-1)%n,j]) for j in range(n)] for i in range(n)])
nc=n*n;nf=2*nc
Dv=np.zeros((nc,nf));Fv=np.zeros(nf)
for i in range(n):
  for j in range(n):
    f=idx(i,j);Dv[idx(i,j),f]+=1;Dv[idx(i+1,j),f]-=1;Fv[f]=Fx[i,j]
    g=nc+idx(i,j);Dv[idx(i,j),g]+=1;Dv[idx(i,j+1),g]-=1;Fv[g]=Fy[i,j]
print("div-free check max|Dv F|",abs(np.matmul(Dv,Fv)).max())
def Pi(weights):  # weights: dict offset->w along the line (offset relative to the 'lower' cell)
    P=np.zeros((nf,nc))
    for i in range(n):
      for j in range(n):
        for o,w in weights.items():
            P[idx(i,j),idx(i+o,j)]+=w; P[nc+idx(i,j),idx(i,j+o)]+=w
    return P
for name,wts in [("2pt avg",{0:.5,1:.5}),("4pt 4th",{-1:-1/16,0:9/16,1:9/16,2:-1/16}),("upwind-ish 3pt",{-1:-1/6,0:5/6,1:1/3})]:
    N=np.matmul(np.matmul(Dv,np.diag(Fv)),Pi(wts));S=0.5*(N+N.T)-0.5*np.diag(np.matmul(Dv,Fv));print(name,"||sym(N)-1/2diag(DvF)|| =",np.linalg.norm(S))
