"""#178 E-2 control: the six set-ups that grow by t = 20 with A-1 + B-1, run with the library's potentials (docs/figures/r0_178_e2_control.json)."""
import json
from multiprocessing import get_context
from cases.r0_178_e2 import hydro
CF=[(26.565,128,"gfm"),(45.0,128,"gfm"),(45.0,64,"mean"),(45.0,64,"gfm"),(45.0,32,"mean"),(45.0,32,"gfm")]
def job(a):
    th,n,k,a1=a
    r=hydro(th,0.0137,n=n,t_end=20.0,samples=(1.0,10.0,20.0),kind=k,a1=a1,b1=a1)
    return dict(th=th,n=n,kind=k,fixed=a1,history=[(h['t'],h['cells']) for h in r['history']],failed=r['failed'])
if __name__=="__main__":
    J=[(th,n,k,False) for th,n,k in CF]
    with get_context("spawn").Pool(6) as p: R=p.map(job,J)
    json.dump(R,open("docs/figures/r0_178_e2_control.json","w"),indent=1)
    for r in R: print(r['th'],r['n'],r['kind'],'library',[("%g"%t,"%.1e"%u) for t,u in r['history']],r['failed'])
