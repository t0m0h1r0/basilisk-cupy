"""#482 G7 の順 160（7527306695。F の名指し。行：G7）：形 Pπ(q) の「外の結び」（入る値 `c = R⟨u⟩` を反復で閉じる写像）は、縮小写像か。#518 の 126 節。門つき（`_template.entry12`）。
**方式（同一性）**：89〜94・112・116 節と同じ、拘束つきの帯の並進の模型の時間の形 P（q = 1）・Pπ(q)（格子・質量・発散は試作の MAC・VOF の物：CCD ではなく、
  CCD から導いた作用素でもない）。模型の行列は、台本 `482_147` の測るだけの行 `outer` と同じ作り（`482_128` の `Sub`）。新しい時間の形・解き方は無い。
定理 160-1（126.1 節：証明）：`u₀ = 0` の時の写像 `𝒜：c ↦ R⟨u⟩(c)` は、入る流束の重みのノルム `‖c‖²_F = Σ F_in c²` で `‖𝒜c‖_F ≤ ‖c‖_F`、c ≠ 0 なら不等号は厳密（＝ `‖𝒜‖_F < 1`）。
道具の行（`--tools`）
  (K1) 行列の作りの既知の答え：密度比 1e2・q = 4・C = 1/4 の `I − A_c R` の最小の特異値（全ての段の最小）が、112.2 節の記録 6.158e-01 と ±0.1 %。
  (K2) ノルムの物差し：`𝒜` を恒等写像に替えると 1.000（線の端）、2 倍の写像で 2.000。入る流束が 0 の制御体積は、c を持たない（数を印字）。
  (K3) 拘束を外した鎖（圧力の無い時）の `‖𝒜‖_F` が、式 `max √(F_out/F_in)(1 − W)` に一致（128.1 節）。
  (S1 感度) 重みを外した（ふつうの 2 ノルムの）`‖𝒜‖` は、重みつきの値と違う（重みが効いている事）：密度比 1e3・q = 4 で、相対の差 > 1e-3。
見込み：下の PRED（定理からの堅い行 1 本）。ノルムの値そのもの（1 にどれだけ近いか）の見込みは、置かない（測るだけの行）。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

_spec = importlib.util.spec_from_file_location("p147", os.path.join(_here, "482_147_p_step_solvable.py"))
P147 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P147)
P125, P127, P128 = P147.P125, P147.P127, P147.P128
TY = P147.TY
FIX = dict(P147.FIX, 写像="u₀ = 0 の時の c ↦ R⟨u⟩(c)（形 Pπ(q)。q = 1 は形 P）", ノルム="入る流束の重み Σ F_in c²（入る流束が 0 の制御体積は除く）")


def outer_map(B, k, q):
    """段 k の、(A_c, R, F_in)。`⟨u⟩ = A_u u₀ + A_c c`、`c = R⟨u⟩`（台本 `482_147` の `measure_outer` と同じ作り）。"""
    sb = P128.Sub(B, k, q)
    Z, nz = sb.Z, 4 * sb.n
    Uu, Uc = np.eye(nz), np.zeros((nz, nz))
    Ac = np.zeros((nz, nz))
    for j in range(q):
        W, _W2, X = P127.coef(sb.m[j], sb.m[j + 1], sb.Fin, sb.F)
        Kk = (Z.T / X[None, :]) @ Z
        Yu = np.linalg.solve(Kk, Z.T * (W / X)[None, :])
        Yc = np.linalg.solve(Kk, Z.T * ((1.0 - W) / X)[None, :])
        Vu, Vc = Z @ Yu @ Uu, Z @ (Yu @ Uc + Yc)
        Ac += Vc / q
        Pj = sb._proj(sb.m[j + 1])
        Uu, Uc = (Pj @ (sb.m[j][:, None] * Uu - sb.F[:, None] * Vu), Pj @ (sb.m[j][:, None] * Uc + np.diag(sb.Fin) - sb.F[:, None] * Vc))
    return Ac, sb.R, sb.Fin


def norms(Ac, R, Fin, weighted=True):
    """(`‖𝒜‖`、スペクトル半径、c を持つ制御体積の数)。𝒜 = R A_c を、入る流束が正の制御体積に限る。"""
    idx = np.flatnonzero(Fin > 0)
    A = (R @ Ac)[np.ix_(idx, idx)]
    if weighted:
        w = np.sqrt(Fin[idx])
        A = (w[:, None] * A) / w[None, :]
    return float(np.linalg.norm(A, 2)), float(np.abs(np.linalg.eigvals(A)).max()), len(idx)


def free_rate(B, k):
    """拘束を外した鎖（圧力の無い時）の `‖𝒜‖_F`：`⟨u_i⟩ = (1 − W_i) c_i` なので、ちょうど `max_i √(F_out,i/F_in,i) (1 − W_i)`（128.1 節）。返す：(式の値, 行列から出した値)。"""
    sb = P128.Sub(B, k, 1)
    W, _W2, _X = P127.coef(sb.m[0], sb.m[1], sb.Fin, sb.F)
    idx = sb.Fin > 0
    form = float((np.sqrt(sb.F[idx] / sb.Fin[idx]) * (1.0 - W[idx])).max())
    mat = norms(np.diag(1.0 - W), sb.R, sb.Fin)[0]
    return form, mat


def scan(ratio, q, C, n=32, m=4):
    """全ての段の最大：(重みつきのノルム, スペクトル半径, 拘束を外した鎖の式の値)。"""
    B = P125.get(n, ratio, m, C)
    nm, sr, fr = 0.0, 0.0, 0.0
    for k in range(B.nc):
        a, b, _n = norms(*outer_map(B, k, q))
        nm, sr, fr = max(nm, a), max(sr, b), max(fr, free_rate(B, k)[0])
    return nm, sr, fr


TOOLS = {
    "K1": {"長さ": "N = 32、密度比 1e2、q = 4、C = 1/4、全ての段"},
    "K2": {"長さ": "該当しない：物差し"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、q = 4、C = 1/4、1 つの段"},
    "K3": {"長さ": "N = 32、密度比 1e3、C = 1/4、全ての段"},
}

PRED = {
    "T0（定理 160-1：証明）外の結びの写像は、入る流束の重みのノルムで広がらない：`‖𝒜‖_F ≤ 1`": {
        "線": "N = 32・a = 0・密度比 1e2・1e3・1e6 × q = 1・4・16 × C = 1/4（と、q = 1 では C = 0.9）の 12 組の、全ての段：`‖𝒜‖_F` ≤ 1 + 1e-9",
        "見積もり": "126.1 節の証明（エネルギーの等式で `u₀ = 0`：`Σ F_out⟨u²⟩ ≤ Σ F_in c²`、Jensen、R は入る流束で重みを付けた平均）。厳密な不等号（< 1）は、等号の場合の読みから：値は測るだけ",
        "感度": "S1 感度",
        "時刻": "全ての段",
        "退化": "無い",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"密度比": [1e2, 1e3, 1e6], "小区間": [1, 4, 16], "刻み": [0.25, 0.9]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：行列のノルムを読む（参照の解を使わない）",
        "切り方": "無い：入る流束が正の全ての制御体積・全ての段で読む（入る流束が 0 の制御体積は、c を持たない：定理の前提そのもの）",
    },
}


def tools():
    ok = {}
    B = P125.get(32, 1e2, 4, 0.25)
    smin = np.inf
    for k in range(B.nc):
        Ac, R, _F = outer_map(B, k, 4)
        smin = min(smin, float(np.linalg.svd(np.eye(Ac.shape[0]) - Ac @ R, compute_uv=False).min()))
    ok["K1"] = abs(smin / 6.158e-01 - 1.0) <= 1e-3
    print("(K1) 密度比 1e2・q = 4・C = 1/4：`I − A_c R` の最小の特異値（全ての段の最小）%.4e（112.2 節の記録 6.158e-01）  %s" % (smin, "当たり" if ok["K1"] else "外れ"))
    Ac, R, Fin = outer_map(B, 0, 4)
    n = Ac.shape[0]
    Rinv_like = np.eye(n)
    i1 = norms(np.eye(n), Rinv_like, Fin)[0]
    i2 = norms(2.0 * np.eye(n), Rinv_like, Fin)[0]
    nc = norms(Ac, R, Fin)[2]
    ok["K2"] = abs(i1 - 1.0) <= 1e-12 and abs(i2 - 2.0) <= 1e-12 and 0 < nc <= n
    print("(K2) ノルムの物差し：恒等写像 %.3f、2 倍の写像 %.3f。c を持つ制御体積 %d 個（全体 %d 個）  %s" % (i1, i2, nc, n, "当たり" if ok["K2"] else "外れ"))
    B3 = P125.get(32, 1e3, 4, 0.25)
    Ac, R, Fin = outer_map(B3, B3.nc // 2, 4)
    w_, u_ = norms(Ac, R, Fin)[0], norms(Ac, R, Fin, weighted=False)[0]
    ok["S1 感度"] = abs(u_ / w_ - 1.0) > 1e-3
    print("(S1 感度) 密度比 1e3・q = 4 の 1 つの段：重みつきのノルム %.4f、重みを外したノルム %.4f（違う：重みが効いている）  %s" % (w_, u_, "当たり" if ok["S1 感度"] else "外れ"))
    d3 = max(abs(f_ - m_) for f_, m_ in (free_rate(B3, k) for k in range(B3.nc)))
    ok["K3"] = d3 <= 1e-12
    print("(K3) 拘束を外した鎖：式 `max √(F_out/F_in)(1 − W)` と、行列から出した `‖𝒜‖_F` の差（密度比 1e3・全ての段の最大）%.1e  %s" % (d3, "当たり" if ok["K3"] else "外れ"))
    return ok


COMBOS = [(r, q, 0.25) for r in (1e2, 1e3, 1e6) for q in (1, 4, 16)] + [(r, 1, 0.9) for r in (1e2, 1e3, 1e6)]


def main():
    keys = list(PRED)
    worst = 0.0
    for (ratio, q, C) in COMBOS:
        nm, sr, _fr = scan(ratio, q, C)
        worst = max(worst, nm)
        print("    密度比 %.0e・q = %-2d・C = %-4g：`‖𝒜‖_F` の最大（全ての段）%.6f｜スペクトル半径の最大 %.6f" % (ratio, q, C, nm, sr), flush=True)
    res = {keys[0]: worst <= 1.0 + 1e-9}
    print("T0：外の結びの写像は、流束の重みのノルムで広がらない  %s" % ("当たり" if res[keys[0]] else "外れ"))
    return res


def measure_steps():
    """測るだけ：密度比 1e3・q = 4・C = 1/4 の、段ごとの `‖𝒜‖_F` とスペクトル半径（帯が 1 セル進む間）。"""
    B = P125.get(32, 1e3, 4, 0.25)
    for k in range(B.nc):
        a, b, n = norms(*outer_map(B, k, 4))
        print("    段 %d：`‖𝒜‖_F` %.6f、スペクトル半径 %.6f、c を持つ制御体積 %d 個" % (k, a, b, n), flush=True)


def measure_rate():
    """測るだけ（128 節）：`‖𝒜‖_F` の最大（全ての段）の、刻み C・格子 N・擾乱の波数 m への依り方。密度比 1e3・q = 1。並べる物：拘束を外した鎖の式の値と、
    内部の制御体積（a = b = C）の式 `1 − (1 − e^{−C})/C`。"""
    import math
    for C in (1.0 / 32, 1.0 / 16, 0.125, 0.25, 0.5, 0.9):
        nm, sr, fr = scan(1e3, 1, C)
        print("    C = %-7.5g（N = 32・m = 4）：`‖𝒜‖_F` %.6f｜スペクトル半径 %.6f｜拘束を外した鎖の式 %.6f｜`1 − (1 − e^{−C})/C` %.6f" % (C, nm, sr, fr, 1.0 - (-math.expm1(-C)) / C), flush=True)
    for n in (16, 32, 64):
        nm, sr, fr = scan(1e3, 1, 0.25, n=n)
        print("    N = %-3d（C = 1/4・m = 4）：`‖𝒜‖_F` %.6f｜スペクトル半径 %.6f｜拘束を外した鎖の式 %.6f" % (n, nm, sr, fr), flush=True)
    for m in (2, 4, 8):
        nm, sr, fr = scan(1e3, 1, 0.25, m=m)
        print("    m = %d（C = 1/4・N = 32）：`‖𝒜‖_F` %.6f｜スペクトル半径 %.6f｜拘束を外した鎖の式 %.6f" % (m, nm, sr, fr), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"steps": measure_steps, "rate": measure_rate}, PRED, TOOLS, __file__)
