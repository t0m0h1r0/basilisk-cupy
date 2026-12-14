"""S-ζ3 続（#640：C の独立の確かめ。D の 7717204994 の命題 ζ3-2 を、D の文書を開く前に自前で）。
s85 は相 1 の行だけ。ここは相 2 の行（閉じた箱・壁の面は流束 0）も入れ、全体の D の左の零空間が「全体の定数だけ」かを測る。
方式の名：界面の幾何と、切られたセルの発散の行の結び（CCD は入らない）。基底（い）（ろ）は s85 と同じ。面の速度 u_f は 1 つ・浸りは相 1：a_f／相 2：1−a_f。"""
import numpy as np
def run(R0,cx,cy,basis,L=8):
    inside=lambda X,Y: np.hypot(X-cx,Y-cy)<R0
    ph=np.linspace(0,2*np.pi,800000,endpoint=False); ci=np.floor(cx+R0*np.cos(ph)).astype(int); cj=np.floor(cy+R0*np.sin(ph)).astype(int)
    dl=2*np.pi*R0/len(ph); chg=np.where((ci!=np.roll(ci,1))|(cj!=np.roll(cj,1)))[0]; seq=[(ci[k],cj[k]) for k in chg]; Nc=len(seq)
    G={}
    for a,b in zip(ci,cj): G[(a,b)]=G.get((a,b),0.0)+dl
    s=(np.arange(40)+.5)/40; X,Y=np.meshgrid(s,s,indexing='ij')
    cells=[(i,j) for i in range(-L,L) for j in range(-L,L)]
    vol1={c:inside(c[0]+X,c[1]+Y).mean() for c in cells}
    t=(np.arange(4000)+.5)/4000
    def a(kind,i,j): return inside(*( (np.full_like(t,i),j+t) if kind=='x' else (i+t,np.full_like(t,j)) )).mean()
    faces=[('x',i,j) for i in range(-L+1,L) for j in range(-L,L)]+[('y',i,j) for i in range(-L,L) for j in range(-L+1,L)]
    af={f:a(*f) for f in faces}; fidx={f:k for k,f in enumerate(faces)}
    # 行：(相1, c) が存在 ⇔ vol1>0；(相2, c) ⇔ vol1<1
    cut=set(seq); rows=[(1,c) for c in cells if vol1[c]>1e-9 or c in cut]+[(2,c) for c in cells if vol1[c]<1-1e-9 or c in cut]; ridx={r:k for k,r in enumerate(rows)}
    Db=np.zeros((len(rows),len(faces)))
    for (p,(i,j)) in rows:
        for f,sg in ((('x',i+1,j),1),(('x',i,j),-1),(('y',i,j+1),1),(('y',i,j),-1)):
            if f in fidx:
                w=af[f] if p==1 else 1-af[f]; Db[ridx[(p,(i,j))],fidx[f]]+=sg*w
    nv=Nc if basis=='i' else 2*Nc; Rm=np.zeros((len(rows),nv))
    for k,c in enumerate(seq):
        g=G[c]; c1=ridx[(1,c)]; c2=ridx[(2,c)]
        for r,sg in ((c1,1),(c2,-1)):
            if basis=='i': Rm[r,k]+=sg*g/2; Rm[r,(k+1)%Nc]+=sg*g/2
            else: Rm[r,k]+=sg*g/6; Rm[r,(k+1)%Nc]+=sg*g/6; Rm[r,Nc+k]+=sg*2*g/3
    D=np.hstack([Db,Rm]); sv=np.linalg.svd(D,compute_uv=False); rk=int((sv>1e-9).sum())
    ones=np.ones(len(rows)); ln=len(rows)-rk
    # 相ごとの定数（(1…1,0…0) と (0…0,1…1)）が左の零空間に入るか
    p1=np.array([1.0 if r[0]==1 else 0.0 for r in rows])
    print("  %s：行 %d（相1 %d・相2 %d）・面 %d・界面 %d｜rank D=%d・左の零空間 %d｜全体の定数 %.1e・相 1 だけの定数 %.2f｜D_bulk 単独の左の零空間 %d"%('い' if basis=='i' else 'ろ',len(rows),int(p1.sum()),len(rows)-int(p1.sum()),len(faces),nv,rk,ln,np.abs(ones@D).max(),np.abs(p1@D).max(),len(rows)-int((np.linalg.svd(Db,compute_uv=False)>1e-9).sum())))
for (R0,cx,cy) in ((2.35,.31,.47),(3.37,.31,.47),(2.9,.5,.5)):
    print("円 R=%.2f 中心 (%.2f,%.2f)："%(R0,cx,cy))
    for b in ('i','ro'): run(R0,cx,cy,b)
