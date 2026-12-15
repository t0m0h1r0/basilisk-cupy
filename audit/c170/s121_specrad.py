import numpy as np, importlib.util,sys
sp=importlib.util.spec_from_file_location('s120','s120_spec_check.py')
# s120 を実行せずに assemble だけ使う：ソースから関数を取り出す
src=open('s120_spec_check.py').read().split("for (N,X1,W,rB) in")[0]
ns={};exec(src,ns);assemble=ns['assemble']
N=64;h=1.0/N
fr=[1e-6,1e-4,1e-3,1e-2,0.1,0.3,0.5,0.7,0.9,0.99,0.999,0.9999,0.999999]
for rB in (10.0,1000.0):
    best=(0,None); worst_sig=1e9
    for f1 in fr:
        for f2 in fr:
            X1=(16+f1)*h; X2=(16+22)*h+f2*h  # 帯の幅 22 セル弱
            K,R,Kd,pos,kind=assemble(N,X1,X2-X1,rB)
            lam=np.abs(np.linalg.eigvals(np.linalg.solve(K,R))).max()*h
            A=Kd+R; sig=3*(np.abs(A).sum(1)/K.sum(1)).max()*h
            if lam>best[0]: best=(lam,(f1,f2),sig)
            worst_sig=min(worst_sig,sig/lam)
    print("r=%g：走査（端数 13×13）の ρ(K⁻¹R)h の最大 = %.3f（端数 f1,f2 = %s・その時の σ̂h=%.2f）／予測 1.5√r=%.2f／σ̂/ρ の最小 = %.2f"%(rB,best[0],best[1],best[2],1.5*rB**.5,worst_sig))
print("--- 重い相の切られた幅 θ_h（X2 の直前の節点から X2 まで：重い相が後ろ）・f1=0.5 固定")
for rB in (10.0,100.0,1000.0):
    row=[]
    for th in (1e-1,1e-2,1e-3,1e-4,1e-6,1e-8):
        X1=(16+0.5)*h; X2=(16+22)*h+th*h
        K,R,Kd,pos,kind=assemble(N,X1,X2-X1,rB)
        lam=np.abs(np.linalg.eigvals(np.linalg.solve(K,R))).max()*h
        row.append("θ_h=%.0e:%.1f"%(th,lam))
    print("r=%g："%rB," ".join(row)," 予測 1.5√r=%.1f"%(1.5*rB**.5))
