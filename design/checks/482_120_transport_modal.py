"""#482 自選 順 120（7458774783。行：G2〔R2〕）：76.4 節の見込みの数（文書だけで、流していなかった物）を、台本の値に置き換える。#518 の 76.6 節。門つき（`_template.entry9`）。
何を計算するか（**76.3 節の本そのものの、モードごとの閉じた式。流れの解き手は呼ばない**）：
  周期・単相・一様な運ぶ速度 `U = (1, 0.5)` の Oseen の型。製造解は、G1 の M1・M2 を U で流した物（`u(x − Ut, t)`）：モードごとに `q̂_ex(t) = q̂₀ e^{s t}`、`s = −1 − iω`、`ω = U·k`。
  半離散：`q′ = μ q + Π f̂₀ e^{s t}`、`μ = ν L̂ − i ω̃`、`ω̃ = (U_x κ₁(θ_x) + U_y κ₁(θ_y))/h`（補題 112-1：輸送の記号 = CCD の 1 階の記号）、`L̂`：CCD の 2 階の記号の和。
  射影の対（T₄・T₆）・粘性は `482_111b_t6_modal.py` の `symbols` のまま（#566 の記録を再現した台本：(確)）。輸送と射影は、モードごとの掛け算なので交換する（この台本では、交換子は測らない）。
  時間について厳密な解：`q = e^{μt} a + b (e^{μt} − e^{st})/(μ − s)`。SDIRK2（いまの形。段の時刻 `t + γΔt`・`t + Δt`）：`q_n = Rⁿ a + S b (e^{sT} − Rⁿ)/(e^{sΔt} − R)`。
  誤差は、両成分の最大（`formal.run_P` と同じノルム）。T = 0.5、ν = 0.05（`prototypes/g1/periodic.py` の値）。
道具の行（`--tools`）
  (K1) U = 0 で、`482_111b_t6_modal.py` の `modal`（#566 の記録を再現した物）と同じ値：**誤差の差の絶対値 ≤ 1e-14**（M1・M2 × T₄・T₆ × 半離散・SDIRK2 の 8 組、N = 32）。
       〔線の直し（読む行の前）：はじめは「相対の差 ≤ 1e-10」と置いて外れた（最大 1.2e-8）。厳密解を、この台本は位相で、`482_111b` は式で作るので、場に 1e-16 の丸めの差が出る：
        誤差 9e-9 に対して相対 1e-8。相対の線が、丸め ÷ 誤差 より厳しかった（線の作りの誤り）。式の誤りなら、差は誤差そのものの大きさ（1e-8〜1e-6）になる：絶対値 1e-14 は、その 1e-6 以下〕
  (K2) SDIRK2 の閉じた式が、段を 1 つずつ回した値と合う：N = 8、64 ステップ、U = (1, 0.5)、モードごとの最大の差 ≤ 1e-12。
  (K3) 流した厳密解：フーリエの位相で流した場が、格子の整数倍のずらし（N = 16、t = 0.25：ずれ (4h, 2h)）で `formal._fields` を回した物と合う：差 ≤ 1e-13。
  (S1 感度) 輸送の記号を 2 次の中心差分（`sin θ`）に替えると、M1・N = 16 の空間の誤差が 10 倍以上になる（輸送の誤差を物差しが見る）。
  (M0) 最小の組（印字）：M1・N = 16・24 の空間の誤差と成分。
見込み（`--read`）：P0 だけ（76.4 節の T-8：堅い行）。76.4 節の表の T-1・T-4〜T-7・T-9 の線は、**891d57a で文書に固定済み**：この台本の測るだけの行 `table` が、その線に当てて、当たり・外れを印字する（線は動かさない）。

実行の記録
  2026-12-06 9dc7c92 `--tools`：K1 外れ（相対 1.2e-8）。da0c40f（Rⁿ を log1p に）でも同じ：原因は線の作り（上の K1 の注）。2f11550（K1 を絶対値 1e-14 に）で 5 行とも当たり：
    K1 2.2e-16、K2 6.6e-15、K3 2.2e-16、S1 2.477e-02 ÷ 7.136e-07 = 34711 倍。M0：N = 16 7.1361e-07（÷ θ⁶ 1.9458e-04）、N = 24 6.2692e-08（1.9472e-04）。
  `--read`（2f11550）：P0 +2.26e-14：当たり。見込み 1 本、外れ 0 本。`--ack … 0`。
  `--measure table`（2f11550）：数は #518 の 76.6 節の表（E_s ÷ θ⁶ = 1.9452e-4〜1.9472e-4、E_t ÷ Δt² = 3.024〜3.030〔N = 64〕、T-4 +0.0128、T-5 5.996・5.988、
    T-6 7.1368e-07・6.2746e-08・1.1205e-08、T-7 4.006・4.003、T-9 T₄ 3.927・3.965・3.982／T₆ 6.020・6.016・6.004）。
  `--measure t9`（0d6683b。A の #577 の求め）：M2・T₆・65536 ステップ：N = 32・48・64・96 で 5.806901e-07・5.054353e-08・9.025343e-09・1.062827e-09（傾き 6.021・5.989・5.276）。
    前提の値（32768 と 65536）：−0.0004・+0.0011・+0.0713・+1.3720。時間の誤差の係数 10.18〜10.23。N = 96 は読めない（数は #518 の 76.6 節）。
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
from _template import entry9  # noqa: E402

_spec = importlib.util.spec_from_file_location("p111b", os.path.join(_here, "482_111b_t6_modal.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
F, NU, T_END, GAM = M.F, M.NU, M.T_END, M.GAM
U0 = (1.0, 0.5)
TY = "周期・一様・一様な運ぶ速度（モードごとの閉じた式）"

TOOLS = {
    "K1": {"長さ": "N = 32。SDIRK2 は 256 ステップ"},
    "K2": {"長さ": "N = 8、64 ステップ"},
    "K3": {"長さ": "N = 16、t = 0.25"},
    "S1 感度": {"長さ": "N = 16（時間について厳密）"},
    "M0": {"長さ": "N = 16・24（印字だけ）"},
}

PRED = {
    "P0（76.4 節の T-8）力の無い時の 1 ステップの増幅率は、全てのモードで 1 以下（粘性 + 輸送、輸送だけ）": {
        "線": "N = 16・32・64、ステップ数 8・64・4096、ν = 0.05 と 0：`max |R(Δt μ)| ≤ 1 + 1e-12`（μ = ν L̂ − i ω̃、全てのモード）",
        "見積もり": "SDIRK2（いまの形）は A 安定：`Re z ≤ 0` で `|R(z)| ≤ 1`。輸送の記号は純虚数（補題 112-1）、粘性の記号は負",
        "感度": "S1 感度",
        "時刻": "1 ステップ（Δt = T ÷ ステップ数、T = 0.5）",
        "退化": "無い",
        "床": "該当しない：1 との差を読む行",
        "型": [TY],
        "軸": {"格子": [16, 32, 64], "ステップ数": [8, 64, 4096], "粘性": [0.05, 0.0]},
        "最小": {TY: "該当しない：見積もりではなく、A 安定の定理と、記号の符号。読む行そのものが最小の組"},
    },
}


def parts(n, tmode, U, k1mode="ccd", lapmode="ccd", nu=NU):
    S = M.symbols(n, tmode)
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    k1, k2 = M.ccd_symbols(n)
    if k1mode == "exact":
        k1 = th.copy()
    elif k1mode == "cd2":
        k1 = np.sin(th)
    X = lambda a: a[:, None] + 0 * th[None, :]      # noqa: E731
    Y = lambda a: a[None, :] + 0 * th[:, None]      # noqa: E731
    om_d = (U[0] * X(k1) + U[1] * Y(k1)) / h
    om = (U[0] * X(th) + U[1] * Y(th)) / h
    lam = nu * (S["L"] if lapmode == "ccd" else -(X(th) ** 2 + Y(th) ** 2) / h ** 2)
    return S, lam - 1j * om_d, -1.0 - 1j * om


def sdirk_coef(mu, s, dt, steps):
    gd = GAM * dt
    A = 1.0 / (1.0 - gd * mu)
    Rm1 = gd * mu * A + (1 - GAM) * dt * mu * A * A
    Sc = A * ((1 - GAM) * dt * A * np.exp(s * gd) + gd * np.exp(s * dt))
    R = 1.0 + Rm1
    good = np.abs(R) > 1e-300
    el = np.where(good, np.exp(steps * np.log1p(np.where(good, Rm1, 0.0))), 0.0)   # Rⁿ（1 + … の丸めを避ける：`482_111b` と同じ）
    den = np.expm1(s * dt) - Rm1
    w = Sc * (np.exp(s * dt * steps) - el) / den
    return el, w, R, Sc


def modal_adv(n, sol, tmode, U=U0, t=T_END, steps=None, **kw):
    """t での誤差（両成分の最大）。steps = None：時間について厳密な半離散の解。整数：SDIRK2 の閉じた式。"""
    terms = F.SOLUTIONS[sol]
    S, mu, s = parts(n, tmode, U, **kw)
    q0 = [np.fft.fft2(a) for a in F._fields(n, 0.0, terms, False, "q")]
    f0 = [np.fft.fft2(a) for a in F._fields(n, 0.0, terms, False, "f")]
    gx, gy = S["Tx"] * S["Gx"], S["Ty"] * S["Gy"]
    cx, cy = S["Dx"] * S["Tx"], S["Dy"] * S["Ty"]
    den = cx * gx + cy * gy
    nz = np.abs(den) > 1e-300

    def proj(rx, ry):
        phi = np.where(nz, (cx * rx + cy * ry) / np.where(nz, den, 1.0), 0.0)
        return rx - gx * phi, ry - gy * phi

    a, b = proj(*q0), proj(*f0)
    if steps is None:
        el = np.exp(mu * t)
        w = (el - np.exp(s * t)) / (mu - s)
    else:
        el, w, _R, _Sc = sdirk_coef(mu, s, t / steps, steps)
    q = [el * a[c] + w * b[c] for c in (0, 1)]
    ex = [np.fft.ifft2(q0[c] * np.exp(s * t)).real for c in (0, 1)]
    u = [np.fft.ifft2(q[c]).real for c in (0, 1)]
    eu, ev = float(np.abs(u[0] - ex[0]).max()), float(np.abs(u[1] - ex[1]).max())
    return {"error": max(eu, ev), "u": eu, "v": ev, "field": u, "exact": ex, "a": a, "b": b, "mu": mu, "s": s}


def theta6(n):
    return (2 * math.pi / n) ** 6


def tools():
    ok = {}
    worst = 0.0
    for sol in ("M1", "M2"):
        for tm in ("T4", "T6"):
            for st in (None, 256):
                x, y = modal_adv(32, sol, tm, U=(0.0, 0.0), steps=st)["error"], M.modal(32, sol, tm, steps=st)["error"]
                worst = max(worst, abs(x - y))
                print("    (K1 の組) %s・%s・%s：%.10e ／ %.10e（差 %+.1e）" % (sol, tm, "半離散" if st is None else "SDIRK2 %d" % st, x, y, x - y))
    ok["K1"] = worst <= 1e-14
    print("(K1) U = 0：この台本 − `482_111b` の `modal` の、誤差の差の絶対値の最大（8 組）%.1e  %s" % (worst, "当たり" if ok["K1"] else "外れ"))
    r = modal_adv(8, "M1", "T6", steps=64)
    mu, s, dt = r["mu"], r["s"], T_END / 64
    gd = GAM * dt
    q = [r["a"][c].copy() for c in (0, 1)]
    for k in range(64):
        t0 = k * dt
        for c in (0, 1):
            y1 = (q[c] + gd * r["b"][c] * np.exp(s * (t0 + gd))) / (1 - gd * mu)
            k1 = mu * y1 + r["b"][c] * np.exp(s * (t0 + gd))
            y2 = (q[c] + (1 - GAM) * dt * k1 + gd * r["b"][c] * np.exp(s * (t0 + dt))) / (1 - gd * mu)
            q[c] = y2
    el, w, _R, _Sc = sdirk_coef(mu, s, dt, 64)
    d2 = max(float(np.abs(q[c] - (el * r["a"][c] + w * r["b"][c])).max()) / max(float(np.abs(q[c]).max()), 1e-300) for c in (0, 1))
    ok["K2"] = d2 <= 1e-12
    print("(K2) SDIRK2 の閉じた式 − 段を回した値（N = 8、64 ステップ、相対）%.1e  %s" % (d2, "当たり" if ok["K2"] else "外れ"))
    n, t = 16, 0.25
    ex = modal_adv(n, "M1", "T6", t=t)["exact"]
    sh = F._fields(n, t, F.SOLUTIONS["M1"], False, "q")
    d3 = max(float(np.abs(ex[c] - np.roll(np.roll(sh[c], 4, axis=0), 2, axis=1)).max()) for c in (0, 1))
    ok["K3"] = d3 <= 1e-13
    print("(K3) 流した厳密解：位相で流した場 − 格子のずらし（N = 16、t = 0.25、(4h, 2h)）%.1e  %s" % (d3, "当たり" if ok["K3"] else "外れ"))
    e_ccd, e_cd = modal_adv(16, "M1", "T6")["error"], modal_adv(16, "M1", "T6", k1mode="cd2")["error"]
    ok["S1 感度"] = e_cd >= 10 * e_ccd
    print("(S1 感度) M1・N = 16：輸送の記号を 2 次の中心差分に替えた誤差 %.3e（CCD %.3e の %.0f 倍）  %s" % (e_cd, e_ccd, e_cd / e_ccd, "当たり" if ok["S1 感度"] else "外れ"))
    for n in (16, 24):
        r = modal_adv(n, "M1", "T6")
        ev, ea = modal_adv(n, "M1", "T6", k1mode="exact")["error"], modal_adv(n, "M1", "T6", lapmode="exact")["error"]
        print("(M0) M1・T₆・N = %d：空間の誤差 %.4e（u %.4e・v %.4e）、÷ θ⁶ = %.4e｜粘性の分だけ %.4e、輸送の分だけ %.4e" % (n, r["error"], r["u"], r["v"], r["error"] / theta6(n), ev, ea))
    ok["M0"] = True
    return ok


def main():
    worst = 0.0
    for n in (16, 32, 64):
        for st in (8, 64, 4096):
            for nu in (NU, 0.0):
                _S, mu, _s = parts(n, "T6", U0, nu=nu)
                dt = T_END / st
                A = 1.0 / (1.0 - GAM * dt * mu)
                R = 1.0 + GAM * dt * mu * A + (1 - GAM) * dt * mu * A * A
                worst = max(worst, float(np.abs(R).max()) - 1.0)
    hit = worst <= 1e-12
    print("P0：`max |R| − 1` の最大（18 組）%+.2e  %s" % (worst, "当たり" if hit else "外れ"))
    return {list(PRED)[0]: hit}


def measure_table():
    """76.4 節の表の線（891d57a で固定済み）に、台本の値を当てる。線は動かさない。"""
    sl = lambda e0, e1, n0, n1: math.log(e0 / e1) / math.log(n1 / n0)   # noqa: E731
    print("—— 76.4 節の式の値と、台本の値 ——")
    for n in (16, 24, 32, 48, 64):
        r = modal_adv(n, "M1", "T6")
        ev, ea = modal_adv(n, "M1", "T6", k1mode="exact")["error"], modal_adv(n, "M1", "T6", lapmode="exact")["error"]
        print("E_s（M1・T₆・時間について厳密）N = %d：%.6e（u %.4e・v %.4e）、÷ θ⁶ = %.4e（文書 2.23e-4 の %.3f 倍）｜粘性の分 %.4e、輸送の分 %.4e" % (n, r["error"], r["u"], r["v"], r["error"] / theta6(n), r["error"] / theta6(n) / 2.23e-4, ev, ea))
    r4 = modal_adv(32, "M1", "T4")["error"]
    print("    T₄ で同じ（N = 32）：%.6e（M1 では T に依らない事の確かめ：T₆ との比 %.6f）" % (r4, r4 / modal_adv(32, "M1", "T6")["error"]))
    k1 = M.ccd_symbols(128)[0]
    for n in (16, 32, 64, 128):
        th = 2 * math.pi / n
        kk = M.ccd_symbols(n)[0][1]
        print("T-1 輸送の記号の相対の誤差 ÷ θ⁶（N = %d）：%.4e（式 −1.058e-4 の %.3f 倍）" % (n, (kk - th) / th / th ** 6, (kk - th) / th / th ** 6 / (-1.0 / 9450)))
    print("—— 時間の誤差 ——")
    for n, sts in ((16, (64, 128, 256)), (64, (64, 128, 256, 512))):
        semi = modal_adv(n, "M1", "T6")
        row = []
        for st in sts:
            r = modal_adv(n, "M1", "T6", steps=st)
            d = max(float(np.abs(r["field"][c] - semi["field"][c]).max()) for c in (0, 1))
            row.append("%d：%.4e（÷ Δt² = %.3f）" % (st, d, d / (T_END / st) ** 2))
        print("E_t（M1・T₆・N = %d。閉じた式 − 半離散の最大）：%s　文書 5.74" % (n, "、".join(row)))
    f = [modal_adv(64, "M1", "T6", steps=st)["field"] for st in (64, 128, 256, 512)]
    d = [max(float(np.abs(f[i][c] - f[i + 1][c]).max()) for c in (0, 1)) for i in range(3)]
    print("T-7 時間の次数（N = 64、ステップ数 64〜512 の逐次の差の比）：%.3f・%.3f　線 [3.3, 4.7]：%s" % (d[0] / d[1], d[1] / d[2], "当たり" if all(3.3 <= x <= 4.7 for x in (d[0] / d[1], d[1] / d[2])) else "外れ"))
    print("—— A の本の読む量（ステップ数 65536） ——")
    e1, e2 = modal_adv(32, "M1", "T6", steps=32768)["error"], modal_adv(32, "M1", "T6", steps=65536)["error"]
    v4 = (e1 - e2) / e2
    print("T-4 前提（N = 32、32768 と 65536）：%.6e・%.6e、差 ÷ 65536 の誤差 = %+.4f　見込み 0.08・線 ≤ 0.10：%s" % (e1, e2, v4, "当たり" if abs(v4) <= 0.10 else "外れ"))
    E = {n: modal_adv(n, "M1", "T6", steps=65536)["error"] for n in (16, 24, 32)}
    doc = {16: 8.18e-7, 24: 7.19e-8, 32: 1.28e-8}
    s1, s2 = sl(E[16], E[24], 16, 24), sl(E[24], E[32], 24, 32)
    print("T-5 空間の次数（65536 ステップ）：%.3f・%.3f　線 6 ± 0.3：%s" % (s1, s2, "当たり" if all(abs(x - 6) <= 0.3 for x in (s1, s2)) else "外れ"))
    print("T-6 誤差の大きさ：%s　線 0.8〜1.25 倍：%s" % ("、".join("N = %d %.4e（文書 %.2e の %.3f 倍）" % (n, E[n], doc[n], E[n] / doc[n]) for n in (16, 24, 32)),
                                                  "当たり" if all(0.8 <= E[n] / doc[n] <= 1.25 for n in E) else "外れ"))
    for n in (16, 24, 32):
        semi = modal_adv(n, "M1", "T6")["error"]
        r = modal_adv(n, "M1", "T6", steps=65536)
        d = max(float(np.abs(r["field"][c] - modal_adv(n, "M1", "T6")["field"][c]).max()) for c in (0, 1))
        print("    N = %d：半離散 %.4e、65536 ステップ %.4e、時間の分（場の差の最大）%.3e（÷ 半離散 = %.4f。文書 0.0004・0.005・0.026）" % (n, semi, r["error"], d, d / semi))
    print("—— T-9：M2 の空間の次数（時間について厳密） ——")
    for tm in ("T4", "T6"):
        e = {n: modal_adv(n, "M2", tm)["error"] for n in (32, 48, 64, 96)}
        print("M2・%s：%s、傾き %.3f・%.3f・%.3f" % (tm, "・".join("%.4e" % e[n] for n in (32, 48, 64, 96)), sl(e[32], e[48], 32, 48), sl(e[48], e[64], 48, 64), sl(e[64], e[96], 64, 96)))
    print("    文書の線（T-9）：4 ± 0.2（`T` が 4 次のまま、と書いた：#566 より前の T₄ の話）")
    del k1


def measure_t9():
    """測るだけ（A の #577 の求め：T-9〔M2 の空間の次数〕の、本のステップ数・前提の線の数）。M2・T₆・U = (1, 0.5)。"""
    sl = lambda e0, e1, n0, n1: math.log(e0 / e1) / math.log(n1 / n0)   # noqa: E731
    semi = {n: modal_adv(n, "M2", "T6") for n in (32, 48, 64, 96)}
    print("M2・T₆・時間について厳密：%s、傾き %s" % ("・".join("%.6e" % semi[n]["error"] for n in (32, 48, 64, 96)),
                                          "・".join("%.3f" % sl(semi[a]["error"], semi[b]["error"], a, b) for a, b in ((32, 48), (48, 64), (64, 96)))))
    E = {}
    for st in (16384, 32768, 65536):
        row = []
        for n in (32, 48, 64, 96):
            r = modal_adv(n, "M2", "T6", steps=st)
            E[(n, st)] = r["error"]
            dt_part = max(float(np.abs(r["field"][c] - semi[n]["field"][c]).max()) for c in (0, 1))
            row.append("N = %d：%.6e（時間の分 %.3e、÷ 半離散 %.4f。丸めの積もりの上限 1.3e-16 × ステップ数 ÷ 誤差 = %.1e）" % (n, r["error"], dt_part, dt_part / semi[n]["error"], 1.3e-16 * st / r["error"]))
        print("ステップ数 %d：%s" % (st, "、".join(row)))
    for n in (32, 48, 64, 96):
        print("前提の値（N = %d）：(e(16384) − e(32768)) ÷ e(32768) = %+.4f、(e(32768) − e(65536)) ÷ e(65536) = %+.4f" % (n, (E[(n, 16384)] - E[(n, 32768)]) / E[(n, 32768)], (E[(n, 32768)] - E[(n, 65536)]) / E[(n, 65536)]))
    for st in (32768, 65536):
        print("傾き（ステップ数 %d）：32 → 48 %.3f、48 → 64 %.3f、64 → 96 %.3f" % (st, sl(E[(32, st)], E[(48, st)], 32, 48), sl(E[(48, st)], E[(64, st)], 48, 64), sl(E[(64, st)], E[(96, st)], 64, 96)))
    print("時間の誤差の係数（N = 64、閉じた式 − 半離散の最大 ÷ Δt²）：%s" % "・".join(
        "%.3f" % (max(float(np.abs(modal_adv(64, "M2", "T6", steps=st)["field"][c] - semi[64]["field"][c]).max()) for c in (0, 1)) / (T_END / st) ** 2) for st in (64, 256, 1024)))


if __name__ == "__main__":
    entry9(tools, main, {"table": measure_table, "t9": measure_t9}, PRED, TOOLS, __file__)
