"""#482 順 170〜172（B の 7663457230。ユーザーの指示その 101〜103。行：G1〜G8 の全体）：界面の捉え方を含めた再評価の、D の 3 つの理論の問いの確かめ。`design/482_170_capture_theory.md`。門つき（`_template.entry12`）。
**方式（同一性）**：ここで流すのは、(1) 1 次元の常微分方程式の模型の求積（粘度が跳ぶ定常のせん断・層の模型）、(2) tanh の分布の閉じた式（質量・流束）、(3) 乱数の小さい行列の代数（輸送の作用素・中点則）だけ。
  **流れの解き手・試作・帯の並進の模型は、流さない。CCD そのもの（結合の系）も、流さない。** 測るだけの行 `face` だけが、CCD から導いた面の値（76.1 節：原始関数に CCD の 1 階。`482_167_seam_closure.k_per` の周期の行列：
  **CCD から導いた作用素で、CCD そのものではない**）を、tanh の分布のセルの平均に掛ける。道具の行 K8 の `T` は、`T = I − δ²/24`（法線の向きの 3 点の 2 階の差分：4 次の形の代わり。`T₆` ではない：等式は、対称な `T` なら同じ）。
置き方
  問い 1（順 170）：`(μ u′)′ = −f`、u(0) = 0、u(1) = 1、界面 x_I = 0.4。μ ＝ 1（x < x_I）・r（x > x_I）を、厚さ ε の分布 φ（tanh：`σ(ξ)`、ξ = (x − x_I)/ε。1 次式：`clip((1 + ξ)/2)`）で平滑化。
    補間：'arith'（値の 1 次の補間）・'harm'（逆数の 1 次の補間）。`κ₀ = ∫[1/μ_ε − 1/μ_鋭い]dξ`、`κ₁ = ∫ξ[…]dξ`、`c₋ = ∫_{ξ<0}[…]dξ`。
    層の模型：`(βP′)′ − k²βP = 0`（β = 1/ρ）、y ∈ [−1, 1]、P(−1) = 0、P(1) = 1、界面 y = 0（下が軽い：ρ = 1、上が重い：ρ = r）。読む量：下の端（軽い相の中）の流束 `q = βP′(−1)`。
  問い 2（順 171）：`ρ = 1 + (r − 1)σ((x − s)/k)`（セルの幅 1、厚さ k セル）を、速さ ±1 で C だけ動かした時の、制御体積 [i, i + 1] の質量 m₀・m₁、入る・出る流束の時間積分。
  問い 3（順 172）：速度の制御体積 n 個・面 n_f 本の、乱数の有向グラフ。`(D_v F)_i` ＝ 出る流束 − 入る流束。`N = D_v diag(F) Π`、`N_s = ½(N − Nᵀ) + ½diag(D_v F)`。
道具の行（`--tools`）
  (K1) `κ₀`・`c₋`・`κ₁` の閉じた式と、求積：tanh・arith `κ₀ = −(1 − 1/r)ln r`、`c₋ = −(1 − 1/r)ln(1 + r)`。1 次式・arith `κ₀ = 2 ln r/(r − 1) − 1 − 1/r`。tanh・harm `κ₀ = 0`、`κ₁ = −(π²/6)(1/r − 1)`（r = 10・1e3・1e-3。差 ≤ 1e-9）。
  (K2) 鋭い界面の、層の模型の閉じた式 `q = k/[sinh k cosh k (r + 1)]` と、区分ごとの常微分方程式の積分（r = 10・1e3。相対の差 ≤ 1e-8）。
  (K3) `max_φ (r − 1)φ(1 − φ)/(1 + (r − 1)φ) = (√r − 1)/(√r + 1)`、場所 `φ = 1/(√r + 1)`（r = 10・1e3・1e6。格子の探索との差 ≤ 1e-6）。
  (K4) 質量の収支 `m₁ = m₀ + 入る − 出る`（閉じた式どうし。≤ 1e-11）と、鋭い界面（k = 0）の既知の答え：重い相が入り始める軽い制御体積で `a = 入る ÷ m₀ = C r`（C = 1/4、r = 1e3：250）。
  (K5) 2 点の面の値 `û = θ ũ_上流 + (1 − θ) ũ_下流`（F > 0）：`ũᵀ[N − ½diag(D_vF)]ũ = (θ − ½) Σ F (ũ_上流 − ũ_下流)²`（θ = ½・1・0.8。差 ≤ 1e-11）。
  (K6) 既知の等号（補題 170-1 の等号の場合）：2 つの値だけを取る分布では、`平均(1/ρ) − [同じ平均の質量の、鋭い分布の 平均(1/ρ)]` = 0（≤ 1e-13）。
  (K7) 周期の線の上の面の値の作用素の向き（`û = μ + Kδ`）：`sin` のセルの平均から作った面の値の誤差が、N = 32 → 64 で 50〜80 分の 1（6 次）。
  (K8) MAC・周期・2 次元の 2 つの等式：(a) `D_vF_v = A D_cF_c`（速度の制御体積の質量 ＝ 隣の 2 セルの平均、流束 ＝ 同じ平均：≤ 1e-12。流束を平均しない形では破れる：> 1e-2）。
       (b) 拘束が `D₀Tu = 0` の時、一様な密度の質量の式の右辺：流束 `Tu` なら 0（≤ 1e-11）、流束 `u` なら 0 でない（> 1e-4）。
  (S1 感度) 補題の物差しが、範囲の外の値を見る：φ が 1 を 0.3 だけ超える部分を持つ分布で、1 次のモーメントが正になる例（> 0）。
  (S2 感度) 中点則の物差しが、流束の食い違いを見る：運動量の側の流束を 1% ずらすと、一様な速度のずれ > 1e-6。平方根の平均を「平均の平方根」に替えると、> 1e-9。
見込み：下の PRED（証明・導出からの行 5 本）。測るだけの行：`face`（CCD から導いた面の値の、tanh の分布での範囲の外れ）、`path`（ε の取り方ごとの、せん断の模型の誤差の表）、
  `tensor`（層の模型で、向きで補間を分けた形の誤差：**始めは「ε の 2 次・係数は 1 の程度」と見て PRED に置くつもりだったが、最小の組で、係数が密度比に比例する大きさと分かり、見込みから外した**）。
"""
from __future__ import annotations

import importlib
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from scipy.integrate import quad, solve_ivp  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

XI = 0.4


def sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, float)))


def phi_prof(xi, prof):
    if prof == "tanh":
        return sig(xi)
    return np.clip(0.5 * (1.0 + np.asarray(xi, float)), 0.0, 1.0)


def prop(xi, r, prof, interp):
    """物性の値。ξ → −∞ で 1、ξ → +∞ で r。'arith'：値の 1 次の補間。'harm'：逆数の 1 次の補間。"""
    p = phi_prof(xi, prof)
    if interp == "arith":
        return 1.0 + (r - 1.0) * p
    return 1.0 / (1.0 + (1.0 / r - 1.0) * p)


def moment(r, prof, interp, power=0):
    """`∫ ξ^power [1/μ_ε − 1/μ_鋭い] dξ` を、(ξ < 0 の側, ξ > 0 の側) で返す。"""
    L = 80.0 if prof == "tanh" else 1.0

    def f(x, s):
        return (x ** power) * (1.0 / float(prop(x, r, prof, interp)) - 1.0 / s)
    a = quad(lambda x: f(x, 1.0), -L, 0.0, epsabs=1e-14, epsrel=1e-13, limit=500)[0]
    b = quad(lambda x: f(x, r), 0.0, L, epsabs=1e-14, epsrel=1e-13, limit=500)[0]
    return a, b


def shear(r, eps, prof="tanh", interp="arith", f=0.0, xs=(0.25, XI, 0.75)):
    """`(μu′)′ = −f`、u(0) = 0、u(1) = 1。`u = τ₀J₀ − fJ₁`、`J₀ = ∫₀ˣ1/μ`、`J₁ = ∫₀ˣx/μ`。eps = 0：鋭い界面（閉じた式）。eps > 0：求積（閉じた式の κ を使わない）。返す：xs での u。"""
    xs = list(xs)
    if eps == 0:
        J0 = lambda x: x if x <= XI else XI + (x - XI) / r                                       # noqa: E731
        J1 = lambda x: 0.5 * x * x if x <= XI else 0.5 * XI * XI + 0.5 * (x * x - XI * XI) / r    # noqa: E731
    else:
        w = 80.0 * eps if prof == "tanh" else eps
        brk = [XI - w, XI - 0.25 * w, XI, XI + 0.25 * w, XI + w]

        def J(x, pw):
            pts = [0.0] + [b for b in brk if 0.0 < b < x] + [x]
            return sum(quad(lambda t: (t ** pw) / float(prop((t - XI) / eps, r, prof, interp)), pts[i], pts[i + 1], epsabs=1e-15, epsrel=1e-13, limit=400)[0] for i in range(len(pts) - 1))
        J0 = lambda x: J(x, 0)   # noqa: E731
        J1 = lambda x: J(x, 1)   # noqa: E731
    tau0 = (1.0 + f * J1(1.0)) / J0(1.0)
    return np.array([tau0 * J0(x) - f * J1(x) for x in xs]), tau0


def _layer_int(rho_n, beta_t, brk, k):
    s = np.array([0.0, 1.0])
    for i in range(len(brk) - 1):
        sol = solve_ivp(lambda y, v: [rho_n(y) * v[1], k * k * beta_t(y) * v[0]], (brk[i], brk[i + 1]), s, method="DOP853", rtol=1e-12, atol=1e-13)
        s = sol.y[:, -1]
    return 1.0 / s[0]


def layer_q(r, eps, mode="arith", k=math.pi, numeric_sharp=False):
    """層の模型の、下の端の流束 `βP′(−1)`。mode：'arith'（法線・接線とも、ρ の 1 次の補間）・'harm'（とも、1/ρ の 1 次の補間）・'tensor'（法線に ρ の 1 次、接線に 1/ρ の 1 次）。eps = 0：鋭い界面。"""
    if eps == 0 and not numeric_sharp:
        return k / (math.sinh(k) * math.cosh(k) * (r + 1.0))
    if eps == 0:
        return _layer_int(lambda y: 1.0 if y < 0 else r, lambda y: 1.0 if y < 0 else 1.0 / r, [-1.0, 0.0, 1.0], k)
    ar = lambda y: float(prop(y / eps, r, "tanh", "arith"))    # noqa: E731
    ha = lambda y: float(prop(y / eps, r, "tanh", "harm"))     # noqa: E731
    rho_n = ha if mode == "harm" else ar
    beta_t = (lambda y: 1.0 / ar(y)) if mode == "arith" else (lambda y: 1.0 / ha(y))
    w = min(80.0 * eps, 0.9)
    return _layer_int(rho_n, beta_t, [-1.0, -w, -0.2 * w, 0.0, 0.2 * w, w, 1.0], k)


def layer_pred(r, eps, mode, k=math.pi):
    """導出（1 次の実効の跳びの条件）：`q_ε/q_鋭い − 1`。'arith'：`[βP′] = εκ_β k²P`、`κ_β = −(1 − 1/r)ln r`。'harm'：`[P] = εκ_ρ βP′`、`κ_ρ = −(r − 1)ln r`。"""
    lr = (1.0 - 1.0 / r) * math.log(r) / (1.0 + 1.0 / r)
    t = math.tanh(k) if mode == "arith" else 1.0 / math.tanh(k)
    return 1.0 / (1.0 - eps * k * t * lr) - 1.0


def prim_rho(x, s, r, k):
    x = np.asarray(x, float)
    if k == 0:
        return x + (r - 1.0) * np.maximum(x - s, 0.0)
    return x + (r - 1.0) * k * np.logaddexp(0.0, (x - s) / k)


def cv_rates(r, k, C, s, sgn, cells):
    """制御体積 [i, i + 1]（i ∈ cells）。分布の位置 s → s + sgn·C。返す：(m₀, m₁, 入る, 出る)。sgn = +1：流れは +x（入る面は左）。"""
    i = np.asarray(cells, float)
    m0 = prim_rho(i + 1, s, r, k) - prim_rho(i, s, r, k)
    m1 = prim_rho(i + 1, s + sgn * C, r, k) - prim_rho(i, s + sgn * C, r, k)
    if sgn > 0:
        fin = prim_rho(i, s, r, k) - prim_rho(i - C, s, r, k)
        fout = prim_rho(i + 1, s, r, k) - prim_rho(i + 1 - C, s, r, k)
    else:
        fin = prim_rho(i + 1 + C, s, r, k) - prim_rho(i + 1, s, r, k)
        fout = prim_rho(i + C, s, r, k) - prim_rho(i, s, r, k)
    return m0, m1, fin, fout


def gmax(r):
    return (math.sqrt(r) - 1.0) / (math.sqrt(r) + 1.0)


def graph(rng, n=30, nf=90):
    Dv = np.zeros((n, nf))
    up, dn = np.zeros(nf, int), np.zeros(nf, int)
    for f in range(nf):
        i, j = rng.choice(n, 2, replace=False)
        Dv[i, f], Dv[j, f] = 1.0, -1.0
        up[f], dn[f] = i, j
    return Dv, up, dn


def pi_general(rng, n, up, dn):
    R = 0.3 * rng.standard_normal((len(up), n))
    R[np.arange(len(up)), up] += 1.0
    R[np.arange(len(up)), dn] += 1.0
    return R / R.sum(1, keepdims=True)


def n_split(Dv, F, Pi):
    N = Dv @ (F[:, None] * Pi)
    return 0.5 * (N - N.T) + 0.5 * np.diag(Dv @ F), N


def g_mid(rng, variant="ok", n=30, nf=90, npr=12, dt=0.1, ratio=1e3):
    """`g = M^{1/2}u` の中点則 + 拘束。返す：(エネルギーの相対の差, 一様な速度のずれ, 運動量の和の差, 質量の最小)。variant：'ok'・'flux'（運動量の側の流束を 1% ずらす）・'rootmean'（平均の平方根）。"""
    Dv, up, dn = graph(rng, n, nf)
    Pi = pi_general(rng, n, up, dn)
    M0 = np.exp(rng.uniform(0.0, math.log(ratio), n))
    F = rng.standard_normal(nf)
    F *= 0.5 * M0.min() / (dt * np.abs(Dv).dot(np.abs(F)).max())
    M1 = M0 - dt * Dv @ F
    root = np.sqrt(0.5 * (M0 + M1)) if variant == "rootmean" else 0.5 * (np.sqrt(M0) + np.sqrt(M1))
    Fm = F * (1.0 + 0.01 * rng.standard_normal(nf)) if variant == "flux" else F
    Ns, N = n_split(Dv, Fm, Pi)
    Sk = 0.5 * (N - N.T)
    A = -(Sk / root[:, None]) / root[None, :]
    R = rng.standard_normal((npr, n))
    D = R - R.mean(1, keepdims=True)
    B = D / root[None, :]
    Z = np.zeros((npr, npr))
    Kmat = np.block([[np.eye(n) - 0.5 * dt * A, dt * B.T], [B, Z]])

    def step(g0):
        rhs = np.concatenate(((np.eye(n) + 0.5 * dt * A) @ g0, -B @ g0))
        return np.linalg.solve(Kmat, rhs)[:n]
    g0 = rng.standard_normal(n)
    g1 = step(g0)
    en = abs(g1 @ g1 - g0 @ g0) / (g0 @ g0)
    mom = abs(np.sqrt(M1) @ g1 - np.sqrt(M0) @ g0) / np.abs(np.sqrt(M0) * g0).sum()
    gu = step(np.sqrt(M0) * 1.7)
    uni = float(np.abs(gu / np.sqrt(M1) - 1.7).max())
    return en, uni, mom, float(min(M0.min(), M1.min()))


def face_op(M):
    mod = importlib.import_module("482_167_seam_closure")
    return mod.k_per(M)[0]


def face_vals(ubar, K):
    """周期の線：面 f（セル f と f + 1 の間）の値 `û = μ + Kδ`。"""
    nxt = np.roll(ubar, -1)
    return 0.5 * (ubar + nxt) + K @ (nxt - ubar)


def mac_rows(rng, n=12):
    """(a) `D_vF_v = A D_cF_c`。(b) 拘束 `D₀Tu = 0` と、質量の式の流束。周期・2 次元・MAC・h = 1。"""
    Fx, Fy = rng.standard_normal((n, n)), rng.standard_normal((n, n))                 # Fx[i, j]：セル (i, j) の右の面。Fy[i, j]：上の面
    divc = (Fx - np.roll(Fx, 1, 0)) + (Fy - np.roll(Fy, 1, 1))                         # セル (i, j) の D_cF_c
    lhs = 0.5 * (divc + np.roll(divc, -1, 0))                                          # A D_cF_c：x の速度の制御体積（セル i と i + 1 の間）
    Fvx = 0.5 * (Fx + np.roll(Fx, 1, 0))                                               # セル i の中心の面：左右の面の流束の平均
    Fvy = 0.5 * (Fy + np.roll(Fy, -1, 0))                                              # 角 (i + 1/2, j + 1/2) の面：セル i・i + 1 の上の面の平均
    rhs = (np.roll(Fvx, -1, 0) - Fvx) + (Fvy - np.roll(Fvy, 1, 1))
    bad = (np.roll(Fvx, -1, 0) - Fvx) + (Fy - np.roll(Fy, 1, 1))                       # 流束を平均しない形（上の面を、左のセルの物だけに）
    a_ok, a_bad = float(np.abs(lhs - rhs).max()), float(np.abs(lhs - bad).max())
    T = lambda v, ax: v - (np.roll(v, 1, ax) - 2.0 * v + np.roll(v, -1, ax)) / 24.0    # noqa: E731
    div0 = lambda u, v: (u - np.roll(u, 1, 0)) + (v - np.roll(v, 1, 1))                # noqa: E731
    u, v = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    kx = 2.0 * math.pi * np.fft.fftfreq(n)[:, None]
    ky = 2.0 * math.pi * np.fft.fftfreq(n)[None, :]
    tx, ty = 1.0 + (2.0 - 2.0 * np.cos(kx)) / 24.0, 1.0 + (2.0 - 2.0 * np.cos(ky)) / 24.0
    dx, dy = 1.0 - np.exp(-1j * kx), 1.0 - np.exp(-1j * ky)
    uh, vh = np.fft.fft2(u), np.fft.fft2(v)
    den = np.abs(dx * tx) ** 2 + np.abs(dy * ty) ** 2
    den[0, 0] = 1.0
    lam = (dx * tx * uh + dy * ty * vh) / den
    u = np.fft.ifft2(uh - np.conj(dx * tx) * lam).real
    v = np.fft.ifft2(vh - np.conj(dy * ty) * lam).real
    b_ok = float(np.abs(div0(T(u, 0), T(v, 1))).max())
    b_bad = float(np.abs(div0(u, v)).max())
    return a_ok, a_bad, b_ok, b_bad


TOOLS = {
    "K1": {"長さ": "該当しない：求積（相対の許し 1e-13）と閉じた式"},
    "K2": {"長さ": "該当しない：常微分方程式の積分（相対の許し 1e-12）と閉じた式"},
    "K3": {"長さ": "該当しない：φ の格子 2e6 点の探索"},
    "K4": {"長さ": "該当しない：閉じた式どうし（1 ステップ）"},
    "K5": {"長さ": "該当しない：n = 30・面 90 本・乱数 50 組"},
    "K6": {"長さ": "該当しない：乱数 200 組"},
    "K7": {"長さ": "該当しない：周期の線 N = 32・64"},
    "K8": {"長さ": "該当しない：12 × 12 の周期の格子・乱数"},
    "S1 感度": {"長さ": "該当しない：1 つの分布"},
    "S2 感度": {"長さ": "該当しない：乱数 20 組・1 ステップ"},
}

T1 = "1 次元の定常のせん断の模型（粘度の跳び。厚さ ε の平滑化と、鋭い界面の解の差）"
T2 = "界面をまたぐ 1 本の線の上の、値が 2 つの相の値の間に在る分布"
T3 = "層の模型（界面に沿う波数 k の成分。tanh の分布）"
T4 = "平らな界面の tanh の分布を、一様な速さで動かした時の、制御体積の質量と流束"
T5 = "乱数の有向グラフの上の、輸送の作用素と、`g = M^{1/2}u` の中点則 + 拘束"

PRED = {
    "P1（証明：模型の閉じた式。170.1 節）せん断の模型：離れた所の誤差 ＝ `εκ₀` の式、界面の上の誤差 ＝ `ε c₋` の式（どちらも ε の 1 次。harm では `κ₀ = 0` で、離れた所は 0・界面の上は残る）。力つきで harm の時、離れた所は `f ε²κ₁` の式": {
        "線": "r = 10・1e3・1e-3 × ε = 4e-3・2e-3・1e-3 × 補間 arith・harm（tanh）：x = 0.25・0.75 の誤差と式の差 ≤ 1e-9、x = x_I の誤差と式の差 ≤ 1e-9。harm・力 f = 3：x = 0.25 の誤差 ÷ 式 ∈ [0.999, 1.001]",
        "見積もり": "170.1 節：`u = τ₀J₀ − fJ₁` の閉じた式。分布の裾は `e^{−0.15/ε}` 以下（読む点 x = 0.25 は界面から 0.15。ε ≤ 4e-3 で 5e-17 以下）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "式の値が 0 の組（harm・f = 0 の離れた所）は、差で読む（比で読まない）。f = 3 の式の値は 0 でない",
        "床": 1e3,
        "型": [T1],
        "固定": {"界面": "x_I = 0.4", "分布": "tanh", "読む点": "0.25・0.4・0.75"},
        "軸": {"比": [10, 1e3, 1e-3], "厚さ ε": [4e-3, 2e-3, 1e-3]},
        "最小": {T1: "該当しない：数え上げ・見積もりではなく、閉じた式（証明）"},
        "参照": "無い：比べる相手は、鋭い界面の解の閉じた式（区分的な 1 次式・2 次式）。収束させた助変数・細かい格子の解は、使わない",
        "切り方": "無い：点の値を読む（切らない）",
    },
    "P2（補題 170-1・170-2：証明）値が 2 つの相の値の間に在る分布では、(1) 質量（和）が鋭い分布と同じなら、逆数の和は、鋭い分布より真に小さい。(2) φ ∈ [0, 1] の 1 次のモーメント `∫ξ(φ − H)dξ` は、真に負": {
        "線": "乱数の分布 2000 組（単調・単調でない物を半分ずつ。比は 2〜1e6）：(1) の差 ÷ 鋭い側の値 < −1e-9 が全て。(2) の値 < −1e-9 が全て",
        "見積もり": "170.2 節：`1/ρ` の凸性（弦の下）。`ξ(φ − H) ≤ 0` が、全ての ξ で成り立つ",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの時刻の分布",
        "退化": "2 つの値だけを取る分布（鋭い）は、等号（K6）：乱数の組には入れない",
        "床": 1e6,
        "型": [T2],
        "固定": {"点の数": "400", "区間": "ξ ∈ [−1, 1]"},
        "軸": {"比": [2, 1e6]},
        "最小": {T2: "該当しない：数え上げ・見積もりではなく、補題（証明）"},
        "参照": "無い：2 つの和の差",
        "切り方": "無い：区間の全体で和を取る",
    },
    "P3（導出：1 次の実効の跳びの条件。170.3 節）層の模型：スカラーの補間（arith・harm）では、離れた所（軽い相の中の端）の流束の相対の誤差が、ε の 1 次で、大きさ `ε k ln r` の程度（式 `layer_pred`）": {
        "線": "r = 1e3・k = π：arith・harm で、ε = 1e-3・5e-4・2.5e-4 の `(q_ε/q_鋭い − 1) ÷ 式` ∈ [0.9, 1.1]",
        "見積もり": "170.3 節：薄い層をまたぐ積分（`[P] = εκ_ρ βP′`、`[βP′] = εκ_β k²P`）。次の項は、相対で `ε k ln r` の程度（ε = 1e-3 で 0.02）。最小の組（ε = 8e-3・4e-3）の比は 0.86・0.93（arith）、0.86・0.93（harm）：ε とともに 1 に寄る向き",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "式の値は 0 でない（r = 1e3）。`q_ε/q_鋭い − 1` が 1e-9 以下なら読めない（積分の許しに掛かる）：線の組では 5e-3 以上の見積もり",
        "床": 1e6,
        "型": [T3],
        "固定": {"比": "1e3", "波数": "k = π", "領域": "y ∈ [−1, 1]", "分布": "tanh"},
        "軸": {"厚さ ε": [1e-3, 5e-4, 2.5e-4], "補間": ["arith", "harm"]},
        "最小": {T3: {"組": "この台本の `layer_q`・`layer_pred` を、r = 1e3・k = π・ε = 8e-3 と 4e-3・arith と harm で、見込みの固定の前に流した（値・式は arith・ε = 4e-3 の物）", "値": 0.08821204239294511, "式": 0.09446193502404054,
                      "軸の値": {"厚さ ε": [8e-3, 4e-3], "補間": ["arith", "harm"]}}},
        "参照": "無い：比べる相手は、鋭い界面の閉じた式（K2 で、区分ごとの積分と突き合わせた）。収束させた助変数・細かい格子の解は、使わない",
        "切り方": "無い：端の 1 点の流束を読む",
    },
    "P4（証明。171.1 節）tanh の分布（arith の密度）：`e^{−gC/k} ≤ m₁/m₀ ≤ e^{gC/k}`（`g = (√r − 1)/(√r + 1) < 1`）、`入る ÷ m₀ ≤ C e^{g(1 + C)/k}`、`出る ÷ m₀ ≤ min(1, C e^{g/k})`。密度比に依らない上界 `e^{±C/k}`・`C e^{(1 + C)/k}` を持つ": {
        "線": "k = 0.5・1・2 × r = 10・1e3・1e6 × C = 0.1・0.25・0.5 × 位相 16 個 × 向き 2 つ × 制御体積 −40〜40：3 本の不等式の「左辺 − 右辺」の最大 ≤ 1e-12",
        "見積もり": "171.1 節：`|∂ ln ρ/∂x| ≤ g/k` の積分と、正の関数の積分の比",
        "感度": "S2 感度",
        "時刻": "1 ステップ（始めと終わり。流束は、その間の時間積分）",
        "退化": "無い（質量は正）",
        "床": 1e3,
        "型": [T4],
        "固定": {"分布": "tanh（厚さ k セル）", "速さ": "一様"},
        "軸": {"厚さ k": [0.5, 1, 2], "比": [10, 1e3, 1e6], "C": [0.1, 0.25, 0.5]},
        "最小": {T4: "該当しない：数え上げ・見積もりではなく、不等式（証明）"},
        "参照": "無い：閉じた式どうし",
        "切り方": "無い：全ての制御体積で読む",
    },
    "P5（定理 172-1：証明）`N_s = ½(N − Nᵀ) + ½diag(D_vF̄)` と、`g = M^{1/2}u` の中点則（`M_*^{1/2}` ＝ 平方根の平均）+ 随伴の対の拘束：運動量の和・一様な速度・運動エネルギーを、面の値の作り方 Π（行の和 1。負の重みを含む）・流束 F̄・正の質量に依らずに保つ": {
        "線": "乱数 50 組（n = 30・面 90 本・拘束 12 本・質量の比 1e3）：`N_s` の 3 つの等式の残差 ≤ 1e-10、中点則のエネルギーの相対の差・一様な速度のずれ・運動量の和の相対の差 ≤ 1e-10",
        "見積もり": "172.2 節の証明（`1ᵀD_v = 0`・`Π1 = 1`・`D1 = 0`・歪対称）",
        "感度": "S2 感度",
        "時刻": "1 ステップ",
        "退化": "無い（質量の最小が正の組だけを作る）",
        "床": 1e4,
        "型": [T5],
        "固定": {"グラフ": "乱数の有向グラフ", "Δt": "0.1（質量の変化が、最小の質量の半分以下になるように流束を縮める）"},
        "軸": {"乱数の組": [0, 49]},
        "最小": {T5: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：等式の残差",
        "切り方": "無い：全ての制御体積で読む",
    },
}


def rand_profiles(rng, n, m=400):
    out = []
    for j in range(n):
        r = 10.0 ** rng.uniform(math.log10(2.0), 6.0)
        if j % 2 == 0:
            w = rng.uniform(0.0, 1.0, m) ** rng.uniform(0.5, 6.0)
            p = np.cumsum(w) / w.sum()
        else:
            z = np.convolve(rng.standard_normal(m + 40), np.ones(41) / 41.0, mode="valid")[:m]
            p = (z - z.min()) / (z.max() - z.min())
        out.append((r, np.clip(p, 0.0, 1.0)))
    return out


def lemma_vals(r, p):
    """(補題 170-1 の差 ÷ 鋭い側の値, 補題 170-2 の 1 次のモーメント)。和は、点の平均（離散の Jensen）と、台形。"""
    rho = 1.0 + (r - 1.0) * p
    th = (rho.mean() - 1.0) / (r - 1.0)
    sharp = (1.0 - th) + th / r
    xi = np.linspace(-1.0, 1.0, len(p))
    H = (xi > 0).astype(float)
    y = xi * (p - H)
    m1 = float(((y[1:] + y[:-1]) * 0.5 * np.diff(xi)).sum())
    return float(((1.0 / rho).mean() - sharp) / sharp), m1


def tools():
    ok = {}
    w = 0.0
    for r in (10.0, 1e3, 1e-3):
        a, b = moment(r, "tanh", "arith")
        w = max(w, abs(a + b + (1.0 - 1.0 / r) * math.log(r)), abs(a + (1.0 - 1.0 / r) * math.log(1.0 + r)))
        a, b = moment(r, "lin", "arith")
        w = max(w, abs(a + b - (2.0 * math.log(r) / (r - 1.0) - 1.0 - 1.0 / r)))
        a, b = moment(r, "tanh", "harm")
        w = max(w, abs(a + b), abs(a - (1.0 / r - 1.0) * math.log(2.0)))
        a, b = moment(r, "tanh", "harm", 1)
        w = max(w, abs(a + b + (math.pi ** 2 / 6.0) * (1.0 / r - 1.0)))
    ok["K1"] = w <= 1e-9
    print("(K1) `κ₀`・`c₋`・`κ₁` の閉じた式と求積の差の最大（r = 10・1e3・1e-3）%.1e  %s" % (w, "当たり" if ok["K1"] else "外れ"))
    w = max(abs(layer_q(r, 0.0, numeric_sharp=True) / layer_q(r, 0.0) - 1.0) for r in (10.0, 1e3))
    ok["K2"] = w <= 1e-8
    print("(K2) 鋭い界面の層の模型：閉じた式と、区分ごとの積分の、相対の差の最大 %.1e  %s" % (w, "当たり" if ok["K2"] else "外れ"))
    w = 0.0
    ph = np.linspace(0.0, 1.0, 2000001)
    for r in (10.0, 1e3, 1e6):
        gg = (r - 1.0) * ph * (1.0 - ph) / (1.0 + (r - 1.0) * ph)
        j = int(gg.argmax())
        w = max(w, abs(gg[j] - gmax(r)), abs(ph[j] - 1.0 / (math.sqrt(r) + 1.0)))
    ok["K3"] = w <= 1e-6
    print("(K3) `max (r − 1)φ(1 − φ)/(1 + (r − 1)φ)` と `(√r − 1)/(√r + 1)`、場所 `1/(√r + 1)`：差の最大 %.1e  %s" % (w, "当たり" if ok["K3"] else "外れ"))
    w = 0.0
    cells = np.arange(-40, 41)
    for k in (0.0, 0.5, 2.0):
        for sgn in (1, -1):
            m0, m1, fi, fo = cv_rates(1e3, k, 0.25, 0.3, sgn, cells)
            w = max(w, float(np.abs(m1 - m0 - fi + fo).max() / 1e3))
    m0, m1, fi, fo = cv_rates(1e3, 0.0, 0.25, 1.0, -1, np.array([0]))
    a_sharp = float(fi[0] / m0[0])
    ok["K4"] = w <= 1e-11 and abs(a_sharp - 250.0) <= 1e-9
    print("(K4) 質量の収支の残差 ÷ r の最大 %.1e。鋭い界面（k = 0）：重い相が入り始める軽い制御体積の `入る ÷ m₀` = %.3f（式 C r = 250）  %s" % (w, a_sharp, "当たり" if ok["K4"] else "外れ"))
    rng = np.random.default_rng(5)
    w = 0.0
    for _ in range(50):
        Dv, up, dn = graph(rng)
        F = rng.uniform(0.1, 1.0, Dv.shape[1])
        x = rng.standard_normal(Dv.shape[0])
        for th in (0.5, 1.0, 0.8):
            Pi = np.zeros((Dv.shape[1], Dv.shape[0]))
            Pi[np.arange(len(up)), up], Pi[np.arange(len(up)), dn] = th, 1.0 - th
            N = Dv @ (F[:, None] * Pi)
            val = x @ (N - 0.5 * np.diag(Dv @ F)) @ x
            w = max(w, abs(val - (th - 0.5) * float((F * (x[up] - x[dn]) ** 2).sum())))
    ok["K5"] = w <= 1e-11
    print("(K5) 2 点の面の値：`ũᵀ[N − ½diag(D_vF)]ũ − (θ − ½)ΣF(ũ_上流 − ũ_下流)²` の最大（θ = ½・1・0.8、乱数 50 組）%.1e  %s" % (w, "当たり" if ok["K5"] else "外れ"))
    w = 0.0
    for _ in range(200):
        r = 10.0 ** rng.uniform(0.3, 6.0)
        p = (rng.uniform(0.0, 1.0, 400) < rng.uniform(0.1, 0.9)).astype(float)
        w = max(w, abs(lemma_vals(r, p)[0]))
    ok["K6"] = w <= 1e-13
    print("(K6) 補題 170-1 の等号：2 つの値だけの分布（乱数 200 組）で、差 ÷ 鋭い側の値 の最大 %.1e  %s" % (w, "当たり" if ok["K6"] else "外れ"))
    e = []
    for N in (32, 64):
        x = np.arange(N + 1) / N
        P = -np.cos(2 * math.pi * x + 0.3) / (2 * math.pi)
        ub = (P[1:] - P[:-1]) * N
        e.append(float(np.abs(face_vals(ub, face_op(N)) - np.sin(2 * math.pi * x[1:] + 0.3)).max()))
    ok["K7"] = 50.0 <= e[0] / e[1] <= 80.0
    print("(K7) 周期の線の面の値（`û = μ + Kδ`、面 f ＝ セル f の右）：`sin` での誤差 %.3e・%.3e、比 %.1f（6 次なら 64）  %s" % (e[0], e[1], e[0] / e[1], "当たり" if ok["K7"] else "外れ"))
    a_ok, a_bad, b_ok, b_bad = mac_rows(rng)
    ok["K8"] = a_ok <= 1e-12 and a_bad > 1e-2 and b_ok <= 1e-11 and b_bad > 1e-4
    print("(K8) MAC・周期：(a) `D_vF_v − A D_cF_c` の最大 %.1e（平均しない流束では %.2e）。(b) 拘束 `D₀Tu = 0` の下で、`D₀(Tu)` の最大 %.1e、`D₀u` の最大 %.2e  %s"
          % (a_ok, a_bad, b_ok, b_bad, "当たり" if ok["K8"] else "外れ"))
    xi = np.linspace(-1.0, 1.0, 400)
    p = np.where(xi > 0, 1.0, 0.0) + np.where((xi > 0.5) & (xi < 0.9), 0.3, 0.0)
    y = xi * (p - (xi > 0))
    m1 = float(((y[1:] + y[:-1]) * 0.5 * np.diff(xi)).sum())
    ok["S1 感度"] = m1 > 0
    print("(S1 感度) φ が 1 を 0.3 超える部分（ξ ∈ (0.5, 0.9)）を持つ分布の、1 次のモーメント %+.4f（正：範囲の外の値を、物差しが見る）  %s" % (m1, "当たり" if ok["S1 感度"] else "外れ"))
    rng = np.random.default_rng(9)
    sf = min(g_mid(rng, "flux")[1] for _ in range(20))
    sr = min(g_mid(rng, "rootmean")[1] for _ in range(20))
    ok["S2 感度"] = sf > 1e-6 and sr > 1e-9
    print("(S2 感度) 中点則：運動量の側の流束を 1%% ずらした時の、一様な速度のずれの最小（20 組）%.1e。平方根の平均 → 平均の平方根：%.1e  %s" % (sf, sr, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    # P1
    w_far, w_at, ratio = 0.0, 0.0, []
    for r in (10.0, 1e3, 1e-3):
        us, ts = shear(r, 0.0)
        R1 = XI + (1.0 - XI) / r
        for interp in ("arith", "harm"):
            a, b = moment(r, "tanh", interp)
            k0, cm = a + b, a
            for eps in (4e-3, 2e-3, 1e-3):
                ue, te = shear(r, eps, "tanh", interp)
                d = ue - us
                far = np.array([-us[0] * eps * k0 / (R1 + eps * k0), eps * k0 * (1.0 - us[2]) / (R1 + eps * k0)])
                at = (XI + eps * cm) / (R1 + eps * k0) - us[1]
                w_far = max(w_far, float(np.abs(d[[0, 2]] - far).max()))
                w_at = max(w_at, abs(d[1] - at))
                print("    r = %-6g %-5s ε = %.0e：誤差 x = 0.25 %+.6e・x_I %+.6e・0.75 %+.6e｜式との差 %.1e・%.1e" % (r, interp, eps, d[0], d[1], d[2], float(np.abs(d[[0, 2]] - far).max()), abs(d[1] - at)), flush=True)
        us, ts = shear(r, 0.0, f=3.0)
        k1 = sum(moment(r, "tanh", "harm", 1))
        for eps in (4e-3, 2e-3, 1e-3):
            ue, te = shear(r, eps, "tanh", "harm", f=3.0)
            pred = 3.0 * eps * eps * k1 * 0.25 / R1
            ratio.append((ue[0] - us[0]) / pred)
            print("    r = %-6g harm・力 f = 3・ε = %.0e：x = 0.25 の誤差 %+.6e、式 %+.6e、比 %.6f" % (r, eps, ue[0] - us[0], pred, ratio[-1]), flush=True)
    res[keys[0]] = w_far <= 1e-9 and w_at <= 1e-9 and all(0.999 <= x <= 1.001 for x in ratio)
    print("P1：式との差の最大：離れた所 %.1e・界面の上 %.1e。力つきの比 %.6f〜%.6f  %s" % (w_far, w_at, min(ratio), max(ratio), "当たり" if res[keys[0]] else "外れ"))
    # P2
    rng = np.random.default_rng(21)
    v = np.array([lemma_vals(r, p) for r, p in rand_profiles(rng, 2000)])
    res[keys[1]] = bool((v[:, 0] < -1e-9).all() and (v[:, 1] < -1e-9).all())
    print("P2：補題 170-1 の差 ÷ 鋭い側の値：最大 %+.3e・最小 %+.3e。補題 170-2 の 1 次のモーメント：最大 %+.3e・最小 %+.3e（2000 組）  %s"
          % (v[:, 0].max(), v[:, 0].min(), v[:, 1].max(), v[:, 1].min(), "当たり" if res[keys[1]] else "外れ"))
    # P3
    r, qs = 1e3, layer_q(1e3, 0.0)
    rat, emin = [], 1.0
    for mode in ("arith", "harm"):
        for eps in (1e-3, 5e-4, 2.5e-4):
            E = layer_q(r, eps, mode) / qs - 1.0
            emin = min(emin, abs(E))
            rat.append(E / layer_pred(r, eps, mode))
            print("    %-5s ε = %.2e：`q_ε/q_鋭い − 1` = %+.6e、式 %+.6e、比 %.4f" % (mode, eps, E, layer_pred(r, eps, mode), rat[-1]), flush=True)
    readable = emin > 1e-9
    res[keys[2]] = bool(readable and all(0.9 <= x <= 1.1 for x in rat))
    print("P3：スカラーの補間の比 %.4f〜%.4f%s  %s" % (min(rat), max(rat), "" if readable else "（読めない）", "当たり" if res[keys[2]] else "外れ"))
    # P4
    cells = np.arange(-40, 41)
    w = [-1e9, -1e9, -1e9]
    amax = {}
    for k in (0.5, 1.0, 2.0):
        for r in (10.0, 1e3, 1e6):
            g = gmax(r)
            for C in (0.1, 0.25, 0.5):
                am, bm, lm = 0.0, 0.0, 0.0
                for ph in range(16):
                    for sgn in (1, -1):
                        m0, m1, fi, fo = cv_rates(r, k, C, ph / 16.0, sgn, cells)
                        lr = np.abs(np.log(m1 / m0))
                        w[0] = max(w[0], float((lr - g * C / k).max()))
                        w[1] = max(w[1], float((fi / m0 - C * math.exp(g * (1.0 + C) / k)).max()))
                        w[2] = max(w[2], float((fo / m0 - min(1.0, C * math.exp(g / k))).max()))
                        am, bm, lm = max(am, float((fi / m0).max())), max(bm, float((fo / m0).max())), max(lm, float(lr.max()))
                amax[(k, r, C)] = (am, bm, lm)
    for k in (0.5, 1.0, 2.0):
        print("    k = %.1f・C = 0.25：`入る ÷ m₀` の最大（r = 10・1e3・1e6）%s｜`出る ÷ m₀` %s｜`|ln(m₁/m₀)|` %s｜上界 `C e^{(1+C)/k}` = %.3f・`C/k` = %.3f"
              % (k, "・".join("%.4f" % amax[(k, r, 0.25)][0] for r in (10.0, 1e3, 1e6)), "・".join("%.4f" % amax[(k, r, 0.25)][1] for r in (10.0, 1e3, 1e6)),
                 "・".join("%.4f" % amax[(k, r, 0.25)][2] for r in (10.0, 1e3, 1e6)), 0.25 * math.exp(1.25 / k), 0.25 / k), flush=True)
    res[keys[3]] = all(x <= 1e-12 for x in w)
    print("P4：3 本の不等式の「左辺 − 右辺」の最大 %+.2e・%+.2e・%+.2e  %s" % (w[0], w[1], w[2], "当たり" if res[keys[3]] else "外れ"))
    # P5
    rng = np.random.default_rng(33)
    wn, wg = 0.0, np.zeros(3)
    mmin = 1e9
    for _ in range(50):
        Dv, up, dn = graph(rng)
        Pi = pi_general(rng, Dv.shape[0], up, dn)
        F = rng.standard_normal(Dv.shape[1])
        Ns, N = n_split(Dv, F, Pi)
        x = rng.standard_normal(Dv.shape[0])
        sc = float(np.abs(Ns).sum(1).max())
        wn = max(wn, float(np.abs(Ns.sum(0)).max()) / sc, float(np.abs(Ns.sum(1) - Dv @ F).max()) / sc, abs(x @ (Ns - 0.5 * np.diag(Dv @ F)) @ x) / (sc * (x @ x)))
        en, uni, mom, mm = g_mid(rng)
        wg = np.maximum(wg, [en, uni, mom])
        mmin = min(mmin, mm)
    res[keys[4]] = bool(wn <= 1e-10 and (wg <= 1e-10).all() and mmin > 0)
    print("P5：`N_s` の 3 つの等式の残差の最大 %.1e。中点則：エネルギー %.1e・一様な速度 %.1e・運動量の和 %.1e（質量の最小 %.3f）  %s" % (wn, wg[0], wg[1], wg[2], mmin, "当たり" if res[keys[4]] else "外れ"))
    return res


def measure_face():
    """測るだけ（見込みは置いていない。171.3 節）：CCD から導いた面の値（76.1 節の作用素の、周期の線の行列。**CCD そのものではない**）を、tanh の分布（厚さ k セル）のセルの平均に掛けた時の、
    面の値の範囲の外れ（0 より下・1 より上）と、厳密な点の値との差の最大。位相 16 個の最悪。並べる物：2 点の平均（正の重み）。`r_crit` ＝ 面の密度 `1 + (r − 1)û` が 0 になる密度比 `1 + 1/|min û|`。"""
    M = 512
    K = face_op(M)
    x = np.arange(M + 1, dtype=float)
    print("厚さ k｜CCD から導いた面の値：min û・max(û − 1)・|û − φ| の最大・r_crit｜2 点の平均：min・max − 1・|差| の最大")
    for k in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
        lo, hi, er, lo2, hi2, er2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for ph in range(16):
            x1, x2 = M / 4 + ph / 16.0, 3 * M / 4 + 0.37 + ph / 16.0
            P = k * np.logaddexp(0.0, (x - x1) / k) - k * np.logaddexp(0.0, (x - x2) / k)
            ub = P[1:] - P[:-1]
            ex = sig((x[1:] - x1) / k) - sig((x[1:] - x2) / k)
            uh = face_vals(ub, K)
            u2 = 0.5 * (ub + np.roll(ub, -1))
            lo, hi, er = min(lo, float(uh.min())), max(hi, float(uh.max() - 1.0)), max(er, float(np.abs(uh - ex).max()))
            lo2, hi2, er2 = min(lo2, float(u2.min())), max(hi2, float(u2.max() - 1.0)), max(er2, float(np.abs(u2 - ex).max()))
        print("  %.2f｜%+.3e・%+.3e・%.3e・%s｜%+.1e・%+.1e・%.3e" % (k, lo, hi, er, ("%.3g" % (1.0 + 1.0 / abs(lo))) if lo < -1e-15 else "無い（負にならない）", lo2, hi2, er2), flush=True)


def measure_tensor():
    """測るだけ（見込みは置いていない。170.3 節）：層の模型で、向きで補間を分けた形（tensor：法線に ρ の 1 次の補間、接線に 1/ρ の 1 次の補間。0 次のモーメントは 2 つとも 0）の、
    離れた所の流束の相対の誤差 `E = q_ε/q_鋭い − 1`、隣どうしの傾き、`E ÷ [ε²k²(r − 1)]`。並べる物：スカラーの補間（arith）の E。
    **最小の組の段で、r = 1e3・ε = 8e-3 と 4e-3 の 2 つの値（−0.565・−0.212）を、D は既に見ている**（見込みを置かない理由）。"""
    k = math.pi
    eps = (8e-3, 4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4)
    for r in (10.0, 1e2, 1e3):
        qs = layer_q(r, 0.0)
        E = [layer_q(r, e, "tensor") / qs - 1.0 for e in eps]
        Ea = [layer_q(r, e, "arith") / qs - 1.0 for e in eps]
        sl = ["%.2f" % (math.log(abs(E[i] / E[i + 1])) / math.log(2.0)) for i in range(len(eps) - 1)]
        print("r = %-5g tensor：E（ε = 8e-3 → 1.25e-4）%s" % (r, "・".join("%+.3e" % x for x in E)))
        print("          傾き %s｜`E ÷ [ε²k²(r − 1)]` %s" % ("・".join(sl), "・".join("%+.4f" % (E[i] / (eps[i] ** 2 * k * k * (r - 1.0))) for i in range(len(eps)))))
        print("          arith：E %s" % "・".join("%+.3e" % x for x in Ea), flush=True)


def measure_path():
    """測るだけ（170.4 節の表の数）：せん断の模型（tanh、r = 1e3 と 1e-3）で、ε の取り方ごとの、鋭い界面の解への誤差（界面の上・x = 0.25）。
    (i) ε を固定（1e-2）、(ii) ε = k h（k = 1）、(iii) ε = h^{1/2}・h^{6/7}・h^{3/4}（h = 1/N、N = 64〜1024）。連続の模型の誤差だけ（離散化の誤差は、入れていない）。"""
    Ns = (64, 128, 256, 512, 1024)
    for r in (1e3, 1e-3):
        us, _ = shear(r, 0.0)
        for interp in ("arith", "harm"):
            for name, fe in (("ε = 1e-2（固定）", lambda h: 1e-2), ("ε = h", lambda h: h), ("ε = h^(1/2)/8", lambda h: math.sqrt(h) / 8.0), ("ε = h^(6/7)", lambda h: h ** (6.0 / 7.0)), ("ε = h^(3/4)", lambda h: h ** 0.75)):
                at, far = [], []
                for N in Ns:
                    ue, _ = shear(r, fe(1.0 / N), "tanh", interp)
                    at.append(abs(ue[1] - us[1]))
                    far.append(abs(ue[0] - us[0]))
                sl = lambda v: "・".join("%.2f" % (math.log(v[i] / v[i + 1]) / math.log(2.0)) if min(v[i], v[i + 1]) > 1e-13 else "—" for i in range(len(v) - 1))   # noqa: E731
                print("r = %-6g %-5s %-16s｜界面の上 %s（傾き %s）｜x = 0.25 %s（傾き %s）" % (r, interp, name, "・".join("%.2e" % x for x in at), sl(at), "・".join("%.2e" % x for x in far), sl(far)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"face": measure_face, "path": measure_path, "tensor": measure_tensor}, PRED, TOOLS, __file__)
