"""S-ζ1（#640：C の独立の立て直し：B の #145 7705805480 の 7・13 節から）：切られたセルごとの体積と発散の行・斜めの界面での τ⁰ の数え。方式の名：界面の幾何と、切られたセルの発散の行の結びの式（2 次元・円の界面・固定の格子・相ごとに切る）。CCD は入らない。
(1) V̇_c = |Γ_c|τ_c（運動学）、(2) 相の部分の発散の行 Σ a_f u_f + |Γ_c|τ_c = 0 から V̇_c = −Σ a_f u_f、(3) 全体 Σ_c V̇_c = 0、(4) 切られたセルごとの ∇V_cᵀJ は、発散の行の 1 次結合か、(5) 交点（格子の線ごとの τ⁰）と切られたセルの数・行の階数。"""
import numpy as np
R0, cx, cy = 3.37, 0.31, 0.47
def stream_flux_field(x, y):                       # 発散なしの場：w = (∂ψ/∂y, −∂ψ/∂x)、ψ = sin(0.7x + 0.3) cos(0.5y − 0.2) + 0.3 x y
    px = 0.7 * np.cos(0.7 * x + 0.3) * np.cos(0.5 * y - 0.2) + 0.3 * y; py = -0.5 * np.sin(0.7 * x + 0.3) * np.sin(0.5 * y - 0.2) + 0.3 * x
    return py, -px
def circle_pts(r, tau=None, n=400000):
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False); rr = r(ph) if callable(r) else r; return cx + rr * np.cos(ph), cy + rr * np.sin(ph), ph
# 切られたセルの列：界面を細かく辿って、セルの添字の列
x, y, ph = circle_pts(R0); ci = np.floor(x).astype(int); cj = np.floor(y).astype(int)
chg = np.where((ci != np.roll(ci, 1)) | (cj != np.roll(cj, 1)))[0]
seq = [(ci[k], cj[k]) for k in chg]; Nc = len(seq); cells = sorted(set(seq))
print("円（R = %.2f）：界面を横切る格子の線の交点 = 切られたセルの遷移の数 = %d、切られたセルの数 = %d（重複なし：%s）、偶数：%s" % (R0, Nc, len(cells), len(cells) == Nc, Nc % 2 == 0))
# 運動学の確かめ：界面を、セルごとに一定の法線速度 τ_c で dt だけ動かし、各セルの相 1 の面積の変化を、数値で（細かい格子の面積）
tau = {c: 0.3 * np.sin(1.7 * k + 0.4) for k, c in enumerate(cells)}
def areas(radius_fn, ng=1200):                       # 各セルの相 1（円の内側）の面積：セルごとに ng×ng の標本
    out = {}
    for (i, j) in cells + [(i + di, j + dj) for (i, j) in cells for di in (-1, 0, 1) for dj in (-1, 0, 1)]:
        if (i, j) in out: continue
        xs = i + (np.arange(ng) + 0.5) / ng; ys = j + (np.arange(ng) + 0.5) / ng; X, Y = np.meshgrid(xs, ys, indexing='ij')
        rr = np.hypot(X - cx, Y - cy); phh = np.arctan2(Y - cy, X - cx); out[(i, j)] = (rr < radius_fn(phh)).mean()
    return out
phi_cell = lambda p: np.array([(tau[(int(np.floor(cx + R0 * np.cos(q))), int(np.floor(cy + R0 * np.sin(q))))] if (int(np.floor(cx + R0 * np.cos(q))), int(np.floor(cy + R0 * np.sin(q)))) in tau else 0.0) for q in np.atleast_1d(p).ravel()]).reshape(np.shape(p))
dt = 1e-3; ph_grid = np.linspace(-np.pi, np.pi, 200001); tau_ph = phi_cell(ph_grid)
radius = lambda p: R0 + dt * np.interp(p, ph_grid, tau_ph)
A0 = areas(lambda p: R0 + 0 * p, 1000); A1 = areas(radius, 1000)
# |Γ_c|：セルの中の界面の長さ
G = {c: 0.0 for c in cells}; dl = 2 * np.pi * R0 / len(x)
for a, b in zip(ci, cj):
    if (a, b) in G: G[(a, b)] += dl
err = max(abs((A1[c] - A0[c]) / dt - G[c] * tau[c]) for c in cells)
print("(1) V̇_c と |Γ_c|τ_c の差の最大（dt = 1e-3、1000² の標本）= %.2e（|Γ|τ の大きさ %.2f）" % (err, max(abs(G[c] * tau[c]) for c in cells)))
# (2)(3)：発散なしの場 w の面の流束 a_f u_f（面の相 1 の部分への流束）を、数値積分で。行 Σ a_f u_f + ∫_{Γ_c} w·n = 0（divergence theorem）：τ_c は ∫_Γc w·n / |Γ_c|
def seg_flux(p0, p1, inside, m=2000):                # 線分 p0→p1（セルの面）の、円の内側の部分への、外向き法線の流束：外向き＝セルの外向き。ここは「面の法線」を指定して使う
    t = (np.arange(m) + 0.5) / m; P = p0[None, :] + t[:, None] * (p1 - p0)[None, :]; w = np.array(stream_flux_field(P[:, 0], P[:, 1])).T
    ins = np.hypot(P[:, 0] - cx, P[:, 1] - cy) < R0; nrm = np.array([(p1 - p0)[1], -(p1 - p0)[0]]) / np.linalg.norm(p1 - p0)
    return (w @ nrm * ins).sum() / m * np.linalg.norm(p1 - p0), ins.mean() * np.linalg.norm(p1 - p0)
res = {}; tot = 0.0
for (i, j) in cells:
    faces = [((i, j), (i + 1, j), +1), ((i + 1, j), (i + 1, j + 1), +1), ((i + 1, j + 1), (i, j + 1), +1), ((i, j + 1), (i, j), +1)]   # 反時計回りの辺：外向き法線は (dy, −dx) の向き
    fl = sum(seg_flux(np.array(a, float), np.array(b, float), None)[0] for a, b, _ in faces)
    # 界面の流束（セルの中の弧）：外向き（円の外へ）の法線
    mask = (ci == i) & (cj == j); wx, wy = stream_flux_field(x[mask], y[mask]); nx, ny = (x[mask] - cx) / R0, (y[mask] - cy) / R0
    gam = ((wx * nx + wy * ny) * dl).sum()                 # ∫_Γc w·n（円の外向き）
    # 相 1 の部分の閉曲線（面の内側部分 ＋ 弧）の総流束 = ∫ div w = 0：面の流束（外向き）＋ 弧の流束（外向き）= 0 → fl + gam ≈ 0
    res[(i, j)] = fl + gam; tot += gam
print("(2) 相の部分の行の残り max|Σ_面 a_f u_f + ∫_Γc w·n| = %.2e（発散なしの場・数値積分）" % max(abs(v) for v in res.values()))
print("(3) 全体の体積の変化 Σ_c ∫_Γc w·n = %.2e（閉じた界面：0）" % tot)
# (5) 交点の数え：τ⁰ を交点（格子の線ごと）に置く時：セル c の行が |Γ_c|(τ_入 + τ_出)/2 を読む（台形）：N_c × N_c の巡回の 2 重対角
w_c = np.array([G[c] for c in seq]); M = np.zeros((Nc, Nc))
for k in range(Nc): M[k, k] = w_c[k] / 2; M[k, (k + 1) % Nc] = w_c[k] / 2
sv = np.linalg.svd(M, compute_uv=False)
print("(5) 交点 %d 個・行 %d 本（セルごとの発散の行の τ の部分）：階数 = %d、零空間の次元 = %d（交互の向き τ_k = (−1)^k）、最小の特異値 %.1e" % (Nc, Nc, int((sv > 1e-10 * sv[0]).sum()), int((sv < 1e-10 * sv[0]).sum()), sv[-1]))
for R1 in (2.35, 3.37, 4.61, 5.83, 7.12):
    xx, yy, _ = circle_pts(R1, n=600000); a = np.floor(xx).astype(int); b = np.floor(yy).astype(int); ch = np.where((a != np.roll(a, 1)) | (b != np.roll(b, 1)))[0]
    print("   円 R = %.2f：交点（遷移）= %d（偶数：%s）" % (R1, len(ch), len(ch) % 2 == 0))
