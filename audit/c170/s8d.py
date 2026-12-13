import numpy as np, s8_normal_1d as S, inspect
src=inspect.getsource(S.run).replace("return np.abs(u-ue).max(),np.abs(Uh-Ue).max(),np.abs(pc-pe).max()","return np.abs(T).sum(1).max(),np.linalg.cond(K[:N,:N]) if False else 0,np.linalg.norm(T,2)")
ns=dict(S.__dict__); exec(src,ns)
run2=ns['run']
for r in [1e3,1e-3]:
    out=[]
    for th in [1e-6,1e-3,0.1,0.5,0.9,1-1e-3,1-1e-6]:
        ns['X1']=(20+(1-th))/64; ns['X2']=0.7071; S.X1=ns['X1']; S.X2=ns['X2']
        try: out.append((th,)+run2(64,r))
        except AssertionError: print('assert at th',th)
    print("r",r,"||T~||_inf range %.3f..%.3f"%(min(o[1] for o in out),max(o[1] for o in out)),"||T~||_2 range %.3f..%.3f"%(min(o[3] for o in out),max(o[3] for o in out)))
