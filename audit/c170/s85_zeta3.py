"""S-ζ3（#640：C の独立の立て直し。D の物は見ない）：共通の界面の速度の場 u_Γ = Σ N_a v_a の、発散の行列の全体 D = [D_bulk, R] の階数と左の零空間。小さい円の模型（2 次元・固定の MAC・相 1 ＝円の内側・切られたセルを相ごとに分ける）。
基底 2 通り：(い) 端点（交点）の値だけ（弧の上は線形）：R の行 c ＝ |Γ_c|(v_c + v_{c+1})/2／(ろ) 端点 ＋ 区間の内部の自由度 1 つ（弧の上は 2 次）：R の行 c ＝ |Γ_c|[(v_c + v_{c+1})/6 + (2/3)m_c]。方式の名：界面の幾何と、切られたセルの発散の行の結び（CCD は入らない）。"""
import numpy as np
def build(R0, cx, cy, basis, ng=1200):
    Nmax = int(np.ceil(R0 + abs(cx) + abs(cy))) + 3
    # 相 1 の面積・面の浸り・弧の長さ
    ph = np.linspace(0, 2 * np.pi, 800000, endpoint=False); x = cx + R0 * np.cos(ph); y = cy + R0 * np.sin(ph); ci = np.floor(x).astype(int); cj = np.floor(y).astype(int)
    dl = 2 * np.pi * R0 / len(ph); chg = np.where((ci != np.roll(ci, 1)) | (cj != np.roll(cj, 1)))[0]; seq = [(ci[k], cj[k]) for k in chg]; Nc = len(seq)
    G = {}; 
    for a, b in zip(ci, cj): G[(a, b)] = G.get((a, b), 0.0) + dl
    inside = lambda X, Y: np.hypot(X - cx, Y - cy) < R0
    cells = set()
    for i in range(int(np.floor(cx - R0)) - 1, int(np.floor(cx + R0)) + 2):
        for j in range(int(np.floor(cy - R0)) - 1, int(np.floor(cy + R0)) + 2):
            s = (np.arange(60) + 0.5) / 60; X, Y = np.meshgrid(i + s, j + s, indexing='ij')
            if inside(X, Y).any(): cells.add((i, j))
    # 面：x 面（x = i、y ∈ [j, j+1]）と y 面。浸り a_f
    faces = {}
    def aface(kind, i, j):
        t = (np.arange(4000) + 0.5) / 4000; X, Y = (np.full_like(t, i), j + t) if kind == 'x' else (i + t, np.full_like(t, j))
        return inside(X, Y).mean()
    for (i, j) in cells:
        for kind, (fi, fj) in (('x', (i, j)), ('x', (i + 1, j)), ('y', (i, j)), ('y', (i, j + 1))):
            if (kind, fi, fj) not in faces:
                a = aface(kind, fi, fj)
                if a > 1e-9: faces[(kind, fi, fj)] = a
    cl = sorted(cells); ridx = {c: k for k, c in enumerate(cl)}; fl = sorted(faces); fidx = {f: k for k, f in enumerate(fl)}
    Db = np.zeros((len(cl), len(fl)))
    for (i, j) in cl:
        r = ridx[(i, j)]
        for f, sgn in ((('x', i + 1, j), +1), (('x', i, j), -1), (('y', i, j + 1), +1), (('y', i, j), -1)):
            if f in fidx: Db[r, fidx[f]] += sgn * faces[f]
    # R：切られたセルの列（弧の順）：セルの添字 seq[k]（k = 0..Nc−1）、交点は k と k+1 の間
    nv = Nc if basis == 'i' else 2 * Nc
    Rm = np.zeros((len(cl), nv))
    for k, c in enumerate(seq):
        r = ridx[c]; g = G[c]
        if basis == 'i': Rm[r, k] += g / 2; Rm[r, (k + 1) % Nc] += g / 2
        else: Rm[r, k] += g / 6; Rm[r, (k + 1) % Nc] += g / 6; Rm[r, Nc + k] += 2 * g / 3
    return Db, Rm, len(cl), len(fl), Nc, seq
def analyse(R0, cx, cy):
    out = []
    for basis in ('i', 'ro'):
        Db, Rm, nc, nf, Nc, seq = build(R0, cx, cy, basis); Dm = np.hstack([Db, Rm])
        rk = lambda M: int((np.linalg.svd(M, compute_uv=False) > 1e-9).sum())
        u, s, vt = np.linalg.svd(Dm.T); lnull = int((np.abs(s) < 1e-9).sum()) + max(0, Dm.shape[0] - Dm.shape[1])
        # 左の零空間の次元 = 行数 − 階数
        left = nc - rk(Dm)
        # 参考：R 単独の左の零空間の次元・D_bulk の左の零空間（定数：1）
        leftR = nc - rk(Rm); leftB = nc - rk(Db); ones = np.ones(nc); cons = np.abs(ones @ Dm).max()
        # 右の零空間の、界面の部分：R の右の零空間
        rightR = Rm.shape[1] - rk(Rm)
        print("  基底（%s）：セル（行）%d・面 %d・界面の自由度 %d｜rank D_bulk = %d（左の零空間 %d）｜rank R = %d（左 %d・右 %d）｜rank D = %d（左の零空間 %d）｜1ᵀD の最大 %.2f（定数が左の零空間に入るか）" % ('い' if basis == 'i' else 'ろ', nc, nf, Rm.shape[1], rk(Db), leftB, rk(Rm), leftR, rightR, rk(Dm), left, cons))
    return Nc
for (R0, cx, cy) in ((2.35, 0.31, 0.47), (3.37, 0.31, 0.47), (2.9, 0.5, 0.5)):
    print("円 R = %.2f 中心 (%.2f, %.2f)：" % (R0, cx, cy)); Nc = analyse(R0, cx, cy); print("  交点（切られたセル）の数 N_c = %d（偶数：%s）" % (Nc, Nc % 2 == 0))
