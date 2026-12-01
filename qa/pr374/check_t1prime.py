import sys,json,os,subprocess,numpy as np
sys.path.insert(0,os.getcwd())
from cases import r0_box_exact as B
from prototypes.mac_v1 import v1
R=json.load(open("docs/figures/mac_v1_t1_bands.json"));T=R["rows"]
old={(r["nu"],r["n"],r["dt"],r["t"]):r for r in json.loads(subprocess.check_output(["git","show","0e701e2:docs/figures/mac_v1_t1_bands.json"]))["rows"]}
xg,wg=np.polynomial.legendre.leggauss(8)
w=wq=wl=wo=0.0; G={}
for row in T:
    nu,n,dt,t=row["nu"],row["n"],row["dt"],row["t"];h=1/n;G[(nu,n,dt,t)]=row
    k="V1|D|nu=%g|n=%d|dt=1/%d"%(nu,n,round(1/dt));z=np.load(os.path.join(sys.argv[1],k.replace("|","_").replace("/","-")+".npz"))
    eu,ev=v1._exact("box",n,nu,t);v1nu=B.velocity
    vals,dist=[],[]
    for c,(field,ox,oy) in enumerate(((z["u_t%g"%t],0.0,.5),(z["v_t%g"%t],.5,0.0))):
        i,j=np.indices(field.shape);x,y=(i+ox)*h,(j+oy)*h
        pt=B.velocity(x,y,t)[c]
        # consistency: quadrature of the point function along the face = the face average the tool uses
        av=sum(wi/2*(B.velocity(x,y+s*h/2,t)[0] if c==0 else B.velocity(x+s*h/2,y,t)[1]) for s,wi in zip(xg,wg))
        wq=max(wq,np.abs(av-(eu,ev)[c]).max())
        vals.append(np.abs(field-pt).ravel());dist.append(np.minimum.reduce([x,1-x,y,1-y]).ravel())
    e,d=np.concatenate(vals),np.concatenate(dist)
    for b in range(8):
        m=(d>=b/16-1e-12)&((d<(b+1)/16-1e-12) if b<7 else (d<=.5+1e-12))
        w=max(w,abs(e[m].max()/row["bands"][b]["prototype_point"]-1))
    w=max(w,abs(e[d>=.125-1e-12].max()/row["interior_max"]["prototype_point"]-1))
    o=old[(nu,n,dt,t)]
    for b in range(8):
        for key in ("prototype","current"): wo=max(wo,abs(o["bands"][b][key]/row["bands"][b][key]-1))
rat=[r["interior_max"]["prototype_point"]/r["interior_max"]["prototype"] for r in T]
print("rows",len(T),"point bands vs E fields worst rel %.1e"%w,"| quadrature vs face average %.1e"%wq,"| T1 values vs 0e701e2 %.1e"%wo)
print("interior point/average %.3f..%.3f"%(min(rat),max(rat)),"ratio_point keys:",'ratio_point' in json.dumps(R),"sha ok",R["current_sha256_all_match"],len(R["current_files"]))
for nu in (.05,.18):
    a,b=G[(nu,64,1/4096,1.0)],G[(nu,128,1/4096,1.0)]
    for key in ("prototype","prototype_point"):
        print(nu,key,"64:",["%.3g"%x[key] for x in a["bands"]],"\n   grid",["%.2f"%(x[key]/y[key]) for x,y in zip(a["bands"],b["bands"])],"int %.2f"%(a["interior_max"][key]/b["interior_max"][key]))
allg=[(nu,t,dt,G[(nu,64,dt,t)]["interior_max"]["prototype_point"]/G[(nu,128,dt,t)]["interior_max"]["prototype_point"],G[(nu,64,dt,t)]["interior_max"]["prototype"]/G[(nu,128,dt,t)]["interior_max"]["prototype"]) for nu in (.05,.18) for dt in (1/1024,1/2048,1/4096) for t in (.5,1.0)]
print("interior grid ratio point %.2f..%.2f average %.2f..%.2f"%(min(a[3] for a in allg),max(a[3] for a in allg),min(a[4] for a in allg),max(a[4] for a in allg)))
bg=[G[(nu,64,dt,t)]["bands"][b]["prototype_point"]/G[(nu,128,dt,t)]["bands"][b]["prototype_point"] for nu in (.05,.18) for dt in (1/1024,1/2048,1/4096) for t in (.5,1.0) for b in range(8)]
print("all band grid ratios point %.2f..%.2f"%(min(bg),max(bg)))
