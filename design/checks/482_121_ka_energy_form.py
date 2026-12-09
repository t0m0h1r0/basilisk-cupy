"""#482 自選 順 121（7458870448。行：G7・G2）：K-A の運ぶ値（率の形）は、エネルギーの式の前提 (H)〔`uᵀL(𝓕)u ≤ 0`〕を満たすか。#518 の 84 節。門つき（`_template.entry9`）。
何を計算するか（**試作の関数 `prototypes/mac_v3/ka.py` の `carry`（`rate=True`：予測の段の率の形。39.0 節）を、呼ぶだけ**）：
  1 本の線（周期、N 個の制御体積、質量 1）。面 f（制御体積 f と f + 1 の間）の質量の流束 `𝓕_f`（与える）。運ぶ値 `ĉ = carry(u, 内部の印, 𝓕, …, rate=True)`。
  `L(𝓕) u = −Δ(𝓕 ĉ(u)) + ½ u Δ𝓕`（83.1 節）。`carry` は u について線形なので、単位ベクトルに当てて行列 L を作る。**読む量：`λ_max` = 対称の部分 `(L + Lᵀ)/2` の最大の固有値**
  （＝ `uᵀLu ÷ ‖u‖²` の最大。質量 1 なので、エネルギーの増加率の上限 `d/dt ½‖u‖² ≤ λ_max ‖u‖²`）。(H) ⇔ `λ_max ≤ 0`。
式（84.1 節。`d_f = u_{f+1} − u_f`、`𝓕 > 0`、`χ_f` = 面 f が内部〔K-A の値〕なら 1、帯〔提供側の値〕なら 0）
  (I1) `uᵀLu = Σ_f 𝓕_f d_f (ĉ_f − ½(u_f + u_{f+1}))`（どんな運ぶ値でも）。
  (I3) `uᵀLu = −½ Σ_{χ=0} 𝓕_f d_f² − (1/6) Σ_{χ=1} 𝓕_f (d_f² − d_f d_{f−1})`。
  (I2) 全ての面が K-A：`uᵀLu = −(1/12) Σ 𝓕_f (d_f − d_{f−1})² + (1/12) Σ (𝓕_{f+1} − 𝓕_f) d_f²`。
道具の行（`--tools`）
  (T1) 39.1 節の式 `ĉ = (−u_{f−1} + 5u_f + 2u_{f+1})/6`（内部の面）・`u_f`（帯の面）が、`carry` の出力と合う：乱数の u・乱数の印・正の流束、差 ≤ 1e-14。
  (T2) 恒等式 (I1)(I3)(I2) の残り ≤ 1e-12（乱数。(I1) は負の流束を混ぜた組も）。
  (T3) 既知の答え：一様な流束・全ての面が K-A：`λ_max ≤ 1e-13`、L の記号の実部 = `−(𝓕/3)(1 − cos θ)²`（3 次の風上寄りの値の、既知の散逸。差 ≤ 1e-13）。全ての面が提供側：どんな正の流束でも `λ_max ≤ 1e-13`。
  (S1 感度) 物差しが、正の生成を見る：流束が隣の面で 1 → 5 に跳ぶ（全ての面が K-A）と、`λ_max ≥ 1e-3`（2 × 2 の小行列式の条件 `𝓕_{f−1} ≥ 𝓕_f/4` を外した、既知の違反）。
  (M0) 最小の組（印字）：滑らかな流束 `𝓕 = 1 + a sin(2πx)`、N = 16〜1024、a = 0.2・0.5：`λ_max`、見積もり `E = max_f (Δ𝓕_f)²/(48 𝓕_f)`、堅い上界 `B = (1/3) max(Δ𝓕)⁺`。
       〔段 1 の 1 回目（a5fed0b の時点の台本：N = 16・32 だけ）で、`λ_max` は 4 組とも丸めの 0 だった：D の見積もり（`λ_max ≈ E > 0`）は、この大きさでは当たらない。
        見込みを固定する前に、格子を広げ、流束が等比で上がる配置（上がる区間の長さ X を振る）を足して、正になる条件を見る〕
見込み：下の PRED。**段 1（a5fed0b・fde2126）は、補題の見込み R1 だけ。段 2（このコミット）で、M0 の印字を見た後に、R2・R3 を足して固定した。**

実行の記録
  2026-12-06 段 1（a5fed0b に入った版）`--tools`：5 行とも当たり（T1 4.4e-16、T2 7.1e-15、T3 1.2e-17・3.3e-16・9.4e-16、S1 +1.7051e-02）。M0（N = 16・32）は `λ_max` が 4 組とも丸めの 0：
    D が置こうとしていた見積もり（滑らかな流束なら `λ_max ≈ E > 0`）は当たらない、と分かった（見込みにする前）。
  段 1 の足し（fde2126）`--tools`：滑らかな流束は、a = 0.2 で N ≥ 128、a = 0.5 で N ≥ 64 から正（`λ_max ÷ E` = 0.045〜0.722）。等比で上がる流束は、`√ε X` ≤ 2.56 で 0、≥ 3.07 で正。数は #518 の 84 節。
  段 2（ae09ff3）`--read`：見込み 3 本、外れ 0 本。`--ack … 0`。R1 +6.77e-16（60 組）。R2：`√ε X` = 0.86・1.71・1.74 で λ_max = +2.0e-17・−8.2e-17・+1.7e-16、
    4.83・4.74・6.68・4.81・6.73 で +1.398e-08・+4.503e-06・+1.956e-06・+1.212e-04・+4.841e-05。R3：滑らか a = 0.35 の N = 128・512 で λ_max ÷ E = 0.237・0.546、等比の 5 組 0.194〜0.400。
  〔C の #482 7459236628 の重要 1（12-06）〕見込み R2 の「境は √ε X ≈ π」は、この台本の `ramp_flux` の幾何（[X 面の平ら・上がり・平ら・下がり] の、長さ 4X の周期の線）に限った境。
    平らな部分を長くすると、同じ上がりでも λ_max は正になる（C の数：√ε X = 2.68 で 3.6e-5）。R2 は、その幾何での当たりで、「上がる区間が短ければ (H) が成り立つ」という一般の条件ではない。
"""
from __future__ import annotations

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

from prototypes.mac_v3.ka import carry as ka_carry  # noqa: E402

TK, TM = "全ての面が K-A（内部）", "K-A と提供側が混ざる（切り替えつき）"

TOOLS = {
    "T1": {"長さ": "N = 24、乱数 20 組"},
    "T2": {"長さ": "N = 24、乱数 20 組"},
    "T3": {"長さ": "N = 32"},
    "S1 感度": {"長さ": "N = 32"},
    "M0": {"長さ": "N = 16〜1024（印字だけ）"},
}

PRED = {
    "R1 (H) が成り立つ十分な条件：K-A の面が続く所で流束が下流へ増えず、提供側の面の下流の K-A の面の流束が 6 倍以下なら、`uᵀLu ≤ 0`": {
        "線": "N = 48、乱数の印（内部の割合 0.3・0.6・0.9）× 流束 2 通り（一様／K-A の続く所で下流へ減り、提供側の面で戻る）× 乱数 10 組：`λ_max ≤ 1e-12`",
        "見積もり": "(I3) に `d_f d_{f−1} ≤ ½(d_f² + d_{f−1}²)` を入れると、面 g の `d_g²` の係数は、K-A の面で `(χ_{g+1}𝓕_{g+1} − 𝓕_g)/12`、提供側の面で `−½𝓕_g + χ_{g+1}𝓕_{g+1}/12`（84.2 節の補題 121-1）",
        "感度": "S1 感度",
        "時刻": "該当しない（作用素の 2 次形式）",
        "退化": "無い",
        "床": "該当しない：0 との差を読む行（丸めは 1e-15 の程度）",
        "型": [TM],
        "軸": {"内部の割合": [0.3, 0.6, 0.9], "流束": ["一様", "K-A の続く所で下流へ減る"]},
        "最小": {TM: "該当しない：見積もりではなく、補題 121-1（代数）。読む行そのものが最小の組"},
    },
    "R2 流束が下流へ上がる区間が短ければ (H) は成り立ち、長ければ破れる：境は `√ε X ≈ π`（ε：1 面あたりの相対の上がり、X：区間の面の数）": {
        "線": "全ての面が K-A、流束が等比で上がる配置（比 1.2・2.0・4.0）：`√ε X ≤ 2.0` の 3 組〔(1.2, 4)・(1.2, 16)・(2.0, 4)〕は `λ_max ≤ 1e-12`。"
              "`√ε X ≥ 3.6` の 5 組〔(1.2, 128)・(2.0, 32)・(2.0, 64)・(4.0, 16)・(4.0, 32)〕は `λ_max ≥ 1e-9`。間（2.0〜3.6）の組は読まない",
        "見積もり": "(I2) の連続の極限は `∫[𝓕 y′² − 𝓕′ y²]`（y = d）の符号：`𝓕 = e^{εx}` の区間で、解は波数 √ε で振動し、区間の長さが `π/√ε` を超えると負の向きが出来る（最初の共役の点）。"
                  "M0（比 1.5・3.0、X = 4〜128）：`√ε X` = 2.56 以下の 4 組は 0、3.07 以上の 8 組は正",
        "感度": "S1 感度",
        "時刻": "該当しない（作用素の 2 次形式）",
        "退化": "`√ε X` が 2.0 と 3.6 の間の組は読まない",
        "床": 1e3,   # 正の組の最小の読む量（M0：1.5e-7）÷ 丸め（1e-16 の程度）は 1e9。線 1e-9 ÷ 丸め = 1e7
        "型": [TK],
        "軸": {"上がる比": [1.2, 2.0, 4.0], "区間の面の数": [4, 16, 32, 64, 128]},
        "最小": {TK: {"組": "M0：等比で上がる流束（比 1.5・3.0 × X = 4・8・16・32・64・128）。正になった最小の `√ε X`", "値": 3.07, "式": 3.14,
                      "軸の値": {"上がる比": [1.5, 3.0], "区間の面の数": [4, 8, 16, 32, 64, 128]}}},
    },
    "R3 破れの大きさ：`λ_max` は、局所の式 `E = max_f (Δ𝓕_f)⁺² ÷ (48 𝓕_f)` を超えない（流束の変化の 2 乗に比例：格子を細かくすると h² で小さくなる）": {
        "線": "全ての面が K-A：滑らかな流束（a = 0.35、N = 128・512）と、R2 の正の 5 組：`λ_max ≤ 1.0 × E`。滑らかな流束の 2 つは `λ_max > 0`",
        "見積もり": "係数を凍らせた記号：`(1/12)[4Δ𝓕 s² − 16𝓕 s⁴]`（s = sin(θ/2)）の最大が `Δ𝓕²/(48𝓕)`。M0：`λ_max ÷ E` は 0.045〜0.722（滑らか）、0.09〜0.47（等比。E は上がり切った所の値）：1 に下から近づく",
        "感度": "S1 感度",
        "時刻": "該当しない（作用素の 2 次形式）",
        "退化": "`λ_max` が 1e-12 以下の組（破れていない）は、比を読まない",
        "床": 1e3,   # 読む量の最小（M0 の正の値の最小 1.8e-8）÷ 丸め（1e-16）= 1e8
        "型": [TK],
        "軸": {"流束の形": ["滑らか", "等比で上がる"], "格子": [128, 512]},
        "最小": {TK: {"組": "M0：滑らかな流束（a = 0.2・0.5、N = 16〜1024）と等比で上がる流束（`λ_max ÷ E` の最大：a = 0.5・N = 1024）", "値": 0.722, "式": 1.0,
                      "軸の値": {"流束の形": ["滑らか", "等比で上がる"], "格子": [16, 32, 64, 128, 256, 512, 1024]}}},
    },
}


def cface(u, cvmask, F):
    """試作の `carry` を呼ぶ（線は軸 0。周期。`rate=True`）。u・cvmask：長さ N、F：長さ N（面 f = 制御体積 f と f + 1 の間）。"""
    return ka_carry(u[:, None], cvmask[:, None], F[:, None], None, 1.0, True, "centre", rate=True)[:, 0]


def face_inner(cvmask, F):
    return ka_carry(np.zeros((cvmask.size, 1)), cvmask[:, None], F[:, None], None, 1.0, True, "centre", rate=True, return_inner=True)[1][:, 0]


def Lmat(cvmask, F):
    n = F.size
    L = np.zeros((n, n))
    dF = F - np.roll(F, 1)
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        fc = F * cface(e, cvmask, F)
        L[:, j] = -(fc - np.roll(fc, 1)) + 0.5 * e * dF
    return L


def lam_max(cvmask, F):
    L = Lmat(cvmask, F)
    return float(np.linalg.eigvalsh(0.5 * (L + L.T)).max())


def smooth_flux(n, a):
    return 1.0 + a * np.sin(2 * math.pi * (np.arange(n) + 1.0) / n)


def est(F):
    dF = np.roll(F, -1) - F
    return float(((np.clip(dF, 0, None)) ** 2 / (48 * F)).max()), float(np.clip(dF, 0, None).max() / 3.0)


def ramp_flux(ratio, X):
    return np.concatenate([np.full(X, 1.0), ratio ** (np.arange(X) / X), np.full(X, ratio), ratio ** (1 - np.arange(X) / X)])


def tools():
    ok = {}
    rng = np.random.default_rng(121)
    n = 24
    d1 = d2 = 0.0
    for trial in range(20):
        u = rng.standard_normal(n)
        mask = rng.random(n) < 0.7
        F = 0.5 + rng.random(n)
        c = cface(u, mask, F)
        chi = np.roll(mask, 1) & mask & np.roll(mask, -1)                 # 上流・提供側・受け側が全て内部（𝓕 > 0）
        mine = np.where(chi, (-np.roll(u, 1) + 5 * u + 2 * np.roll(u, -1)) / 6.0, u)
        d1 = max(d1, float(np.abs(c - mine).max()), float(np.abs(chi != face_inner(mask, F)).max()))
        L = Lmat(mask, F)
        q = float(u @ L @ u)
        d = np.roll(u, -1) - u
        i1 = float((F * d * (c - 0.5 * (u + np.roll(u, -1)))).sum())
        i3 = float((-0.5 * F * d ** 2)[~chi].sum() - ((F / 6.0) * (d ** 2 - d * np.roll(d, 1)))[chi].sum())
        d2 = max(d2, abs(q - i1), abs(q - i3))
        allm = np.ones(n, bool)
        q2 = float(u @ Lmat(allm, F) @ u)
        i2 = float(-(F * (d - np.roll(d, 1)) ** 2).sum() / 12.0 + ((np.roll(F, -1) - F) * d ** 2).sum() / 12.0)
        d2 = max(d2, abs(q2 - i2))
        Fs = F * np.where(rng.random(n) < 0.5, 1.0, -1.0)                 # (I1) は、負の流束を混ぜても
        cs = cface(u, mask, Fs)
        d2 = max(d2, abs(float(u @ Lmat(mask, Fs) @ u) - float((Fs * d * (cs - 0.5 * (u + np.roll(u, -1)))).sum())))
    ok["T1"] = d1 <= 1e-14
    print("(T1) 39.1 節の式 − `carry` の出力（20 組。内部の面の印の違いも）%.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    ok["T2"] = d2 <= 1e-12
    print("(T2) 恒等式 (I1)(I3)(I2) の残りの最大（20 組）%.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    n = 32
    allm = np.ones(n, bool)
    L = Lmat(allm, np.full(n, 0.8))
    lk = float(np.linalg.eigvalsh(0.5 * (L + L.T)).max())
    th = 2 * math.pi * np.fft.fftfreq(n)
    sym = np.fft.fft(L[:, 0]).real
    ds = float(np.abs(sym - (-(0.8 / 3.0) * (1 - np.cos(th)) ** 2)).max())
    ld = max(lam_max(np.zeros(n, bool), 0.2 + 3 * rng.random(n)) for _ in range(10))
    ok["T3"] = lk <= 1e-13 and ds <= 1e-13 and ld <= 1e-13
    print("(T3) 一様な流束・全て K-A：λ_max %.1e、記号の実部 − `−(𝓕/3)(1 − cos θ)²` %.1e。全て提供側・乱数の流束 10 組：λ_max の最大 %.1e  %s" % (lk, ds, ld, "当たり" if ok["T3"] else "外れ"))
    F = np.ones(n)
    F[n // 2:] = 5.0
    ls = lam_max(allm, F)
    ok["S1 感度"] = ls >= 1e-3
    print("(S1 感度) 流束が 1 → 5 に跳ぶ（全て K-A）：λ_max = %+.4e  %s" % (ls, "当たり" if ok["S1 感度"] else "外れ"))
    for a in (0.2, 0.5):
        for n in (16, 32, 64, 128, 256, 512, 1024):
            F = smooth_flux(n, a)
            lm = lam_max(np.ones(n, bool), F)
            E, B = est(F)
            print("(M0) 滑らかな流束 a = %.1f・N = %d・全て K-A：λ_max = %+.4e、見積もり E = %.4e（λ_max ÷ E = %.3f）、堅い上界 B = %.4e（÷ B = %.4f）" % (a, n, lm, E, lm / E, B, lm / B))
    for ratio in (1.5, 3.0):
        for X in (4, 8, 16, 32, 64, 128):                                    # X 個の面で、流束が `ratio` 倍に（等比）上がり、残りで戻る
            n = 4 * X
            F = np.concatenate([np.full(X, 1.0), ratio ** (np.arange(X) / X), np.full(X, ratio), ratio ** (1 - np.arange(X) / X)])
            lm = lam_max(np.ones(n, bool), F)
            eps = ratio ** (1.0 / X) - 1.0
            print("(M0) 等比で上がる流束（%.1f 倍を X = %d 個の面で。1 面あたり ε = %.4f、√ε X = %.2f）・全て K-A：λ_max = %+.4e（÷ ε²/48 = %.3f）" % (ratio, X, eps, np.sqrt(eps) * X, lm, lm / (eps * eps / 48)))
    ok["M0"] = True
    return ok


def main():
    rng = np.random.default_rng(1210)
    n = 48
    worst = -9.0
    for frac in (0.3, 0.6, 0.9):
        for kind in ("一様", "減る"):
            for _ in range(10):
                mask = rng.random(n) < frac
                if mask.all():
                    mask[0] = False
                chi = np.roll(mask, 1) & mask & np.roll(mask, -1)
                if kind == "一様":
                    F = np.full(n, 0.5 + rng.random())
                else:                                                      # K-A の続く所で下流へ減り、提供側の面で 1 へ戻す（提供側の面の下流は 6 倍以下）
                    F = np.ones(n)
                    start = int(np.argmin(chi))                            # 提供側の面から始める
                    cur = 1.0
                    for k in range(n):
                        f = (start + k) % n
                        cur = cur * (0.7 + 0.3 * rng.random()) if chi[f] else 1.0
                        F[f] = cur
                    up = np.roll(F, -1) / F
                    assert (up[chi & np.roll(chi, -1)] <= 1.0 + 1e-15).all() and (up[~chi] <= 6.0).all()
                worst = max(worst, lam_max(mask, F))
    hit = worst <= 1e-12
    print("R1：十分な条件を満たす 60 組の λ_max の最大 %+.2e  %s" % (worst, "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}

    hit, rows, pos = True, [], []
    for ratio, X, want in ((1.2, 4, "0"), (1.2, 16, "0"), (2.0, 4, "0"), (1.2, 128, "+"), (2.0, 32, "+"), (2.0, 64, "+"), (4.0, 16, "+"), (4.0, 32, "+")):
        F = ramp_flux(ratio, X)
        lm = lam_max(np.ones(F.size, bool), F)
        eps = ratio ** (1.0 / X) - 1.0
        sx = float(np.sqrt(eps) * X)
        assert (sx <= 2.0) if want == "0" else (sx >= 3.6)
        hit = hit and ((lm <= 1e-12) if want == "0" else (lm >= 1e-9))
        rows.append("(%.1f, %d)：√ε X = %.2f、λ_max = %+.3e" % (ratio, X, sx, lm))
        if want == "+":
            pos.append((ratio, X, lm, est(F)[0]))
    print("R2：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[1]] = hit

    hit, rows = True, []
    for nn in (128, 512):
        F = smooth_flux(nn, 0.35)
        lm, E = lam_max(np.ones(nn, bool), F), est(F)[0]
        hit = hit and (0.0 < lm <= E)
        rows.append("滑らか a = 0.35・N = %d：λ_max = %+.3e、E = %.3e（比 %.3f）" % (nn, lm, E, lm / E))
    for ratio, X, lm, E in pos:
        hit = hit and lm <= E
        rows.append("等比 (%.1f, %d)：λ_max ÷ E = %.3f" % (ratio, X, lm / E))
    print("R3：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    return res


if __name__ == "__main__":
    entry9(tools, main, {}, PRED, TOOLS, __file__)
