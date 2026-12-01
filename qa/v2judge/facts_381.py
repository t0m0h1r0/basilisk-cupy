import json,numpy as np
R=json.load(open("merged.json"))["runs"]
for n,vis in (("64","1.0"),("32","1.0")):
    keys=[k for k in R if k.startswith("W4|0.098|%s|"%n) and k.split("|")[4]==vis]
    first=[];xm=[];df=[];n0s=set();f10=[];f1=[];blew=0
    for k in keys:
        r=R[k];n0=r["n0"];n0s.add("%.2g"%n0)
        for i,a in enumerate(r["attempts"]):
            s=a["S1"]["series"];t=np.array([p[0] for p in s]);x=np.array([p[1] for p in s]);d=np.array([p[2] for p in s])
            v=x[t<=1].max();(f1 if i==0 else f10).append(v);xm.append(x.max());df.append(d.max());blew+=bool(a["S1"].get("blew"))
            if i==len(r["attempts"])-1: first.append(v/(30*n0))
    print(n,"configs",len(keys),"n0",n0s,"attempts",len(f1),len(f10))
    print("  first interval s1 %.3g..%.3g | x10 %s"%(min(f1),max(f1),"%.3g..%.3g"%(min(f10),max(f10)) if f10 else "-"),"| best ratio to 30n0 %.2f"%max(first),"| xmax %.2g df %.2g..%.2g blew %d"%(max(xm),min(df),max(df),blew))
