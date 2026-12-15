"""D の CCD の読みの解の表（design/checks/640_stage2_q3_solutions_ccd.json、head 2669506）の自前の検算（#640：B 7722052379 の 2 節 (2)）。方式の名：(ii)（発散は MAC の積分の形）・読みの中は CCD（内部の 2 行はライブラリ）：持ち上げた変数 z=(z¹,z²) の上の読みと、CCD の連立を拘束として保つ形。
読み方は D の文書の 5 節の終わり・6 節の記述だけ（自前の組み立て）：拘束 `B_v v + A z = 0`、読み `W̃ v = R_v v + R_z z`（端から 4 本は W・Wz、内側は v_i + z²_i/24）、実効の読み W_eff = R_v − R_z A⁻¹ B_v。
CCD の行：内部は D の 6 節の式（ライブラリの行）、端の節点の 2 行は Cv・Cz。検算は s96 と同じ（局所の範囲）＋ CCD の連立の条件数。"""
import json, sys, numpy as np
import s96_check_D_solutions as S
orig_load=S.load
def eff_W(c,o):
    dofs=o['dofs']; idx=o['idx']; n=o['n']
    U=c['unknowns']
    zphase={}
    for ph in 'AB':
        cells=[d[1] for d in dofs if d[0]==ph and d[1] not in('tI','tJ','pI','pJ')]
        zphase[ph]=cells
    zi={}   # (ph,name,comp)->列
    cnt=0
    for ph in 'AB':
        for nm in zphase[ph]:
            for comp in (1,2): zi[(ph,nm,comp)]=cnt; cnt+=1
    nz=cnt; A=np.zeros((nz,nz)); Bv=np.zeros((nz,n)); eq=0; conds={}
    for ph in 'AB':
        cells=zphase[ph]; m=len(cells); base=zi[(ph,cells[0],1)]
        ends={(ph,cells[0]),(ph,cells[-1])}
        # 内部の節点 k=1..m−2：式 r¹・r²（D の 6 節）
        for k in range(1,m-1):
            a=lambda nm,comp: zi[(ph,cells[nm],comp)]
            v=lambda nm: idx[(ph,cells[nm])]
            # r¹：z¹_k + 7/16(z¹_{k−1}+z¹_{k+1}) − 1/16(z²_{k+1} − z²_{k−1}) − 15/16(v_{k+1} − v_{k−1}) = 0
            r=2*(zi[(ph,cells[k],1)]-0)  # 行の添字は z の添字に合わせる（連立は正方）：行 ↔ 節点 k の 2 本
            rows=(zi[(ph,cells[k],1)],zi[(ph,cells[k],2)])
            A[rows[0],a(k,1)]+=1; A[rows[0],a(k-1,1)]+=7/16; A[rows[0],a(k+1,1)]+=7/16; A[rows[0],a(k+1,2)]+=-1/16; A[rows[0],a(k-1,2)]+=1/16
            Bv[rows[0],v(k+1)]+=-15/16; Bv[rows[0],v(k-1)]+=15/16
            A[rows[1],a(k,2)]+=1; A[rows[1],a(k-1,2)]+=-1/8; A[rows[1],a(k+1,2)]+=-1/8; A[rows[1],a(k+1,1)]+=9/8; A[rows[1],a(k-1,1)]+=-9/8
            Bv[rows[1],v(k+1)]+=-3; Bv[rows[1],v(k)]+=6; Bv[rows[1],v(k-1)]+=-3
        # 端の節点の 2 行
        for en in (cells[0],cells[-1]):
            for comp01 in (0,1):
                row=zi[(ph,en,comp01+1)]
                for (rr,col,val) in U['Cv']:
                    if rr[0]==[ph,en] and int(rr[1])==comp01: Bv[row,idx[tuple(col)]]+=float(val)
                for (rr,col,val) in U['Cz']:
                    if rr[0]==[ph,en] and int(rr[1])==comp01: A[row,zi[(ph,col[1][1],int(col[0][1]))]]+=float(val)
        sub=[zi[(ph,nm,cp)] for nm in cells for cp in (1,2)]; conds[ph]=np.linalg.cond(A[np.ix_(sub,sub)])
    # 読み：R_v・R_z
    Rv=np.zeros((n,n)); Rz=np.zeros((n,nz))
    free={}
    for (r,col,val) in U['W']: Rv[idx[tuple(r)],idx[tuple(col)]]+=float(val); free[tuple(r)]=1
    for (r,col,val) in U['Wz']: Rz[idx[tuple(r)],zi[(col[1][0],col[1][1],int(col[0][1]))]]+=float(val); free[tuple(r)]=1
    for ph in 'AB':
        for nm in zphase[ph]:
            r=(ph,nm)
            if r in free: continue
            Rv[idx[r],idx[r]]+=1; Rz[idx[r],zi[(ph,nm,2)]]+=1/24
    Weff=Rv-np.dot(Rz,np.linalg.solve(A,Bv))
    return Weff,conds,A
def run(path):
    d=json.load(open(path))
    for c in d['cases']:
        c2=dict(c); c2['W_free_rows']=[[r[0][0],r[0][1],r[0][0],r[0][1],0.0] for r in c['unknowns']['W']]; fl=lambda L:[[x[0][0],x[0][1],x[1][0],x[1][1],x[2]] for x in L]; c2['C_blocks_upper']=fl(c['unknowns']['C']); c2['X_blocks']=fl(c['unknowns']['X'])
        o=orig_load(c2); Weff,conds,A=eff_W(c,o)
        S.load=lambda case,o=o,W=Weff: {**o,'W':W}
        S.json_N[0]=c['N']; r=S.check(c2); ck=c['check']
        print("ρ比 %s θ=(%s,%s)：(J1) %.1e・(J3) %.1e・(J2) %.1e・(J2′) %.1e｜最小固有値 %.4f（D：%.4f）｜X÷ρ_軽 %.4f（D：%.4f）｜CCD の連立の条件数 B：%.1e・A：%.1e（D：%s）"%(c['density_ratio'],c['theta_I'],c['theta_J'],r['r1'],r['r3'],r['r2'],r['r2p'],r['lam'],ck['lam_min_scaled'],r['xmax'],ck['X_over_rho_light_max'],conds['B'],conds['A'],ck['ccd_system_cond']))
        for (xs,rl,rr,cond,clin,cref,c1l,c1r,xl) in r['ifc']:
            print("   界面 x=%.3f：x_ℓ/ρ_r−x_r/ρ_ℓ=%.5f｜c_lin=%.5f（(ρ_r−ρ_ℓ)/24=%.5f）"%(xs,cond,clin,cref))
        S.load=orig_load
if __name__=='__main__': run(sys.argv[1])

def refined(path):
    """J3・J2′ を、界面ごとに「相の中で 1 つの線形な座標」で測り直す（実効の読みは、窓の外へ尾を引くので、s を界面の中ほどで切り替えると人工的な残りが出る）。"""
    d=json.load(open(path)); out=[]
    for c in d['cases']:
        fl=lambda L:[[x[0][0],x[0][1],x[1][0],x[1][1],x[2]] for x in L]
        c2=dict(c); c2['W_free_rows']=[[r[0][0],r[0][1],r[0][0],r[0][1],0.0] for r in c['unknowns']['W']]; c2['C_blocks_upper']=fl(c['unknowns']['C']); c2['X_blocks']=fl(c['unknowns']['X'])
        o=orig_load(c2); Weff,conds,A=eff_W(c,o); N=c['N']; pos=o['pos']; vol=o['vol']; rh=o['rh']; M=o['M']; n=o['n']; rows=o['rows']
        res3=0; res2p=0
        for kif,xs0 in enumerate(o['ifs'][:2]):
            s_if=np.zeros(n)
            for i,dd in enumerate(o['dofs']):
                # 相の中で 1 つの線形な座標：I は A の側が像 x_I+N（相 A は J の右から I+N まで連続）・J は両相とも x_J
                im=xs0+(N if (kif==0 and dd[0]=='A') else 0); s_if[i]=pos[i]-im
            near=[i for i in range(n) if abs(s_if[i])<=4]
            nr=[i for i in rows if i in near]
            res3=max(res3,np.abs(np.dot(Weff[nr],s_if)-vol[nr]*s_if[nr]).max())
            lhs=np.dot(Weff.T,rh*s_if); rhs=np.dot(M,s_if)
            res2p=max(res2p,np.abs((lhs-rhs)[near]).max())
        out.append((c['density_ratio'],c['theta_I'],res3,res2p))
        print("ρ比 %s θ_I=%s：(J3) %.1e・(J2′) %.1e（界面ごとの線形な座標・|s|≤4 の行・列）"%out[-1])
if __name__=='__main__' and len(sys.argv)>2: refined(sys.argv[1])
