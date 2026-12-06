"""#482 順 108 (ii)（1 次元・時間発展：右辺の直しの項に u_t が入る時、質量の側に何が入るか。対称・増幅なしは保たれるか）。#518 の 73 節。門つき（`_template.entry7`）。
方式：CCD の結合の系の 2 階の作用素から導いた `T = I − (h²/24)D₂` を、随伴の対に使う形 (d)（`482_101_adjoint_library.py` の `build` を呼ぶ。L は変えない）。
**方式の採用の提案ではない**：70 節の直し（h² の項）を、時間発展の式にそのまま当てた時にできる作用素の、構造と最小の組の記録。

式（73.1 節）：`u_t = (βu_x)_x + s`（密度 1・節点の質量は一様）。直しの式の f は `(βu_x)_x = u_t − s`。h² の項だけを取ると
    `L u = (I − K)(u_t − s)`、 **`K = Σ_Γ κ_Γ d_Γ p_Γᵀ`**（界面ごとに階数 1）
    κ_Γ = (h²/2) B₂(a) [1/β]、 d_Γ = (e_g − e_{g+1}) ÷ (h R_g)（切られた区間の両隣の節点の双極子）、 p_Γ = (1 − a) e_g + a e_{g+1}（界面の位置への 1 次の内挿）。
  ＝ **質量の側が `M̃ = I − K`**。実質の作用素は `A = M̃⁻¹ L`。

道具の行（`--tools`）
  (T1) 比 1：K = 0（1e-15）。M̃ = I で、L は対称・固有値 0 以下（既知：62 節の D1・D2）。
  (T2) 定常の極限：`L u = (I − K) f` の解の流束の定数 |c| が、直さない時の 0.1 倍以下（N = 336、比 10、位相 (0.4, 0.8)）。70 節の「h² の項を直す」と同じ物になっている事。
  (S1 感度) K の符号を逆にすると、|c| が直さない時の 1.5 倍以上（符号の取り違えを見分ける）。
  (M0) 印字だけ：κ d の大きさ（界面ごと）、`1 − κ pᵀd`（M̃ の、1 でない固有値）。

見込み：下の PRED（U1）。**固有値の全体・増幅の大きさは、式で置けない：記録だけ（読む行で印字する）。**

実行の記録
  見込み U1 を固定した版 719d6e0。
  道具の行（`--tools`、約 10 秒）：全て当たり。
    (T1) 比 1：|K| = 0、L の対称からの外れ 4.7e-16、固有値の最大 ÷ 大きさ −8.9e-17
    (T2) 定常の極限：c = −8.555e-06 → 2.067e-07（比 0.024）  (S1) K の符号を逆：c = −1.732e-05（比 2.02）
    (M0) κ ÷ (hR)：比 10 で 0.004〜0.072、位相 (0.1, 0.9) で 0.18。比 1e3 で 0.004〜0.091、位相 (0.1, 0.9) で 0.38。1 − κ pᵀd：0.982〜1.30
  読む行（`--read`、約 30 秒）：見込み 1 本、外れ 0 本。`--ack … 0`。
    U1 当たり：8 組 × 低い側 5 本で、ずれの測った値と式 v_kᵀK v_k が 3〜4 桁まで一致（例：−8.346e-06／−8.347e-06、1.962e-05／1.962e-05）。
    記録：M̃ の非対称 0.052〜0.38。(I − K)⁻¹L の固有値は 176 本とも実数（虚部 0）、実部の最大 ÷ 大きさ ≤ 9e-18。
          1 段の 2 ノルム（τ = h）と冪（200 回まで）の最大は、後ろ向き Euler・台形とも 1.000000（8 組。印字は 6 桁）。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry7  # noqa: E402

_spec = importlib.util.spec_from_file_location("p101", os.path.join(_here, "482_101_adjoint_library.py"))
P101 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P101)
W, PH = P101.W, P101.PH
CASES = [(ph, r) for r in (10.0, 1e3) for ph in PH + ((0.1, 0.9),)]

TOOLS = {
    "T1": {"長さ": "N = 96（行列の恒等式）"},
    "T2": {"長さ": "N = 336（c は h² の大きさ 1e-5、直した後は h³）"},
    "S1 感度": {"長さ": "N = 336（同）"},
    "M0": {"長さ": "N = 176（印字だけ）"},
}

PRED = {
    "U1 低い側の固有値は実数のままで、ずれは 1 次の摂動の式 v_kᵀK v_k に合う": {
        "線": "N = 176、位相 4 つ × 比 10・1e3（8 組）：0 でない固有値の、絶対値の小さい側 5 本で、(I − K)⁻¹L の固有値の虚部 ≤ 1e-9 |λ|、"
              "相対のずれ λ̃_k/μ_k − 1 と、式 v_kᵀK v_k（v_k：L の、長さ 1 の固有ベクトル）の差が、0.2 |式| + 2e-5 以下",
        "見積もり": "L v = λ (I − K) v の 1 次の摂動：δλ/μ = vᵀK v = Σ_Γ κ (vᵀd)(pᵀv)。滑らかな v では (vᵀd) ≈ −v′(Γ)/(R/h)、ずれは h の 1 次の大きさ（1e-3〜1e-2）。"
                  "単純な実数の固有値は、小さい実数の摂動で実数のまま",
        "感度": "S1 感度",
        "時刻": "該当しない：半離散の作用素の固有値（時間の段は、記録の行だけ）",
        "退化": "固有値が重なる（隣との相対の差 < 1e-6）組は、その本を除く",
        "床": "該当しない：ずれ 1e-4〜1e-2 に対して、密行列の固有値の丸めは 1e-12",
        "最小": "該当しない：数え上げの見込みではない",
    },
}


def b2(a):
    return a * a - a + 1.0 / 6.0


def parts(n, ph, r, sign=1.0):
    """(L, K, 情報)。K = Σ κ d pᵀ（h² の項）。"""
    L, b, T, info = P101.build(n, ph, r, "adjoint")
    g1, g2, a1, a2, x1, x2, beta, R = info
    h = 1.0 / n
    K = np.zeros((n, n))
    rows = []
    for g, a, jb in ((g1, a1, 1.0 / r - 1.0), (g2, a2, 1.0 - 1.0 / r)):
        kap = 0.5 * h * h * b2(a) * jb
        d = np.zeros(n)
        d[g], d[(g + 1) % n] = 1.0 / (h * R[g]), -1.0 / (h * R[g])
        p = np.zeros(n)
        p[g], p[(g + 1) % n] = 1.0 - a, a
        K += sign * kap * np.outer(d, p)
        rows.append((kap / (h * R[g]), 1.0 - sign * kap * float(p @ d)))
    return L, K, info, b, T, rows


def flux_const(n, ph, r, K=None):
    """定常：L u = (I − K) f を解いた時の、流束の定数（切られた区間から 10 より遠い面の F̃ − F* の平均）。"""
    L, K0, info, b, T, _ = parts(n, ph, r)
    g1, g2, a1, a2, x1, x2, beta, R = info
    K = np.zeros((n, n)) if K is None else K
    x, u, f = P101.exact(n, ph, r)
    rhs = f - K @ f
    sol = np.linalg.lstsq(L, rhs - rhs.mean(), rcond=1e-13)[0]
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    Gd = -Dm.T
    h = 1.0 / n
    gam = np.zeros(n)                                                      # 流束の読み：F̃ = b Tᵀ(Gd u − γ)。(I − K) f = f + (1/h) Dm (b γ) となる γ を、K f から戻す
    for g in (g1, g2):
        gam[g] = -(K @ f)[g] * h * R[g]
    Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
    ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
    c0 = -(ip / r - ip) / (Lp / r + Lm)
    d = b * (T.T @ (Gd @ sol - gam)) - (np.sin(W * (np.arange(n) + 0.5) / n) + c0)
    idx = np.arange(n)
    df = np.minimum(np.minimum(np.abs(idx - g1), n - np.abs(idx - g1)), np.minimum(np.abs(idx - g2), n - np.abs(idx - g2)))
    return float(d[df > 10].mean())


def step_norms(L, Mt, tau, kmax=200):
    """後ろ向き Euler・台形の 1 段の 2 ノルムと、冪（k ≤ kmax）の 2 ノルムの最大。質量の内積は一様（節点の質量 h）。"""
    out = {}
    for name, S in (("BE", np.linalg.solve(Mt - tau * L, Mt)), ("TR", np.linalg.solve(Mt - 0.5 * tau * L, Mt + 0.5 * tau * L))):
        P = np.eye(L.shape[0])
        pm = 0.0
        for _ in range(kmax):
            P = S @ P
            pm = max(pm, float(np.linalg.norm(P, 2)))
        out[name] = (float(np.linalg.norm(S, 2)), pm)
    return out


def tools():
    ok = {}
    L, K, info, b, T, rows = parts(96, PH[1], 1.0)
    sym = float(np.abs(L - L.T).max() / np.abs(L).max())
    ev = np.linalg.eigvalsh(0.5 * (L + L.T))
    ok["T1"] = float(np.abs(K).max()) <= 1e-15 and sym <= 1e-10 and ev.max() <= 1e-9 * abs(ev.min())
    print("(T1) 比 1：|K| の最大 %.1e、L の対称からの外れ %.1e、固有値の最大 ÷ 大きさ %.1e  %s" % (np.abs(K).max(), sym, ev.max() / abs(ev.min()), "当たり" if ok["T1"] else "外れ"))
    n = 336
    K = parts(n, PH[1], 10.0)[1]
    c0, c1, c2 = flux_const(n, PH[1], 10.0), flux_const(n, PH[1], 10.0, K), flux_const(n, PH[1], 10.0, -K)
    ok["T2"] = abs(c1) <= 0.1 * abs(c0)
    ok["S1 感度"] = abs(c2) >= 1.5 * abs(c0)
    print("(T2) 定常の極限：c = %.3e（直さない）→ %.3e（L u = (I − K) f。比 %.3f）  %s" % (c0, c1, abs(c1 / c0), "当たり" if ok["T2"] else "外れ"))
    print("(S1 感度) K の符号を逆：c = %.3e（比 %.2f）  %s" % (c2, abs(c2 / c0), "当たり" if ok["S1 感度"] else "外れ"))
    for ph, r in CASES:
        rows = parts(176, ph, r)[5]
        print("(M0) 位相 %s 比 %g：κ ÷ (h R)＝ %.4f・%.4f｜1 − κ pᵀd ＝ %.4f・%.4f" % (ph, r, rows[0][0], rows[1][0], rows[0][1], rows[1][1]))
    ok["M0"] = True
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    n = 176
    h = 1.0 / n
    hit = True
    for ph, r in CASES:
        L, K, info, b, T, rows = parts(n, ph, r)
        Ls = 0.5 * (L + L.T)
        mu, V = np.linalg.eigh(Ls)
        order = np.argsort(np.abs(mu))
        Mt = np.eye(n) - K
        lam = np.linalg.eigvals(np.linalg.solve(Mt, L))
        lam_sorted = lam[np.argsort(np.abs(lam))]
        ok, txt = True, []
        for j in range(1, 6):                                              # 0 番目は定数（固有値 0）
            k = order[j]
            if min(abs(mu[k] - mu[order[j - 1]]), abs(mu[k] - mu[order[j + 1]])) < 1e-6 * abs(mu[k]):
                txt.append("（重なり：除く）")
                continue
            lt = lam_sorted[j]
            shift = lt.real / mu[k] - 1.0
            pred = float(V[:, k] @ K @ V[:, k])
            good = abs(lt.imag) <= 1e-9 * abs(lt) and abs(shift - pred) <= 0.2 * abs(pred) + 2e-5
            ok &= good
            txt.append("%.3e／%.3e%s" % (shift, pred, "" if good else "✗"))
        hit &= ok
        asym = float(np.abs(K - K.T).max())
        sc = np.abs(lam).max()
        nm = step_norms(L, Mt, h)
        print("U1 位相 %s 比 %g：ずれ 測／式（低い側 5 本）%s  %s" % (ph, r, "・".join(txt), "当たり" if ok else "外れ"))
        print("    記録：M̃ の非対称（要素の最大）%.3e｜(I − K)⁻¹L の固有値：実部の最大 ÷ 大きさ %.2e、虚部の最大 ÷ 大きさ %.2e、複素数の本数 %d／%d"
              "｜1 段の 2 ノルム（τ = h）後ろ向き Euler %.6f（冪の最大 %.6f）、台形 %.6f（冪の最大 %.6f）"
              % (asym, lam.real.max() / sc, np.abs(lam.imag).max() / sc, int((np.abs(lam.imag) > 1e-9 * sc).sum()), n, nm["BE"][0], nm["BE"][1], nm["TR"][0], nm["TR"][1]))
    return {k: bool(hit) for k in PRED}


if __name__ == "__main__":
    entry7(tools, main, {}, PRED, TOOLS, __file__)
