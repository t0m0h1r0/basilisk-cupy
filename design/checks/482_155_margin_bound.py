"""#482 自選 順 155（7523345171。行：G2・G7）：形 P の内の連立の強制性の定数 μ（補題 147-1 の余裕 `1 − ½(F_in + F_out)X`）の下限。#518 の 120 節。門つき（`_template.entry12`）。
**方式（同一性）**：89〜94・112・119 節と同じ、拘束つきの帯の並進の模型の時間の形 P（格子・質量・発散は試作の MAC・VOF の物：CCD ではなく、CCD から導いた作用素でもない）。新しい方式・解き方は無い（既に在る係数の式の、不等式）。
記号：`a = F_in/m₀`、`b = F_out/m₀`（制御体積ごとの、流束 ÷ 始めの質量）、`ν = max(a, b)`、`m₁/m₀ = 1 + a − b > 0`。89 節の閉じた形 `W = [1 − (1 + a − b)^{−b/(a − b)}]/b`、`μ = 1 − ½(1 + b/a)(1 − W)`。
定理 155-1（120.1 節：証明）：(i) **`μ ≥ 1/(2(1 + ν))`**。(ii) 満ちる側（a ≥ b）では **`μ ≥ ½(1 − b/a) + ½(1 + b/a)/(1 + a)`**（≥ `½(1 − b/a)`：a がどれだけ大きくても）。(iii) 空く側（b > a）で `b ≤ 1` なら **`μ ≥ ½`**。
道具の行（`--tools`）
  (K1) 閉じた形の μ と、台本 `482_147` の `margin`（`482_127` の係数の関数）の差：乱数 2 万組（a・b ∈ [1e-3, 30]、`m₁/m₀ ≥ 1e-3`）で ≤ 1e-9。
  (K2) 既知の答え：a = b で `μ = (1 − e^{−a})/a`、b = 0 で `μ = ½(1 + ln(1 + a)/a)`：差 ≤ 1e-13。
  (S1 感度) 物差し（`μ × 下限の逆数` の最小）が、成り立たない下限を見る：`μ ≥ 1/(1 + ν)` は、(a, b) = (99, 99.99) で破れる（比 < 0.6）。
見込み：下の PRED（定理からの堅い行 4 本。T3 は、T0〜T2 を流した後に、証明が付いたので足した：T0 の乱数の、条件つきの部分）。次数・大きさの見込みは無い。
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
P125, P127 = P147.P125, P147.P127
TY = "形 P の係数の式（制御体積 1 つ：a = F_in/m₀、b = F_out/m₀）"
TYM = P147.TY
FIX = dict(P147.FIX, 係数="89 節の閉じた形（流束の率が一定・質量が正）")
RATIOS, CS = P147.RATIOS, P147.CS


def W_cf(a, b):
    """89 節の重み W の閉じた形（桁落ちしない書き方）。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = a - b
    small = np.abs(s) < 1e-9
    ex = np.where(small, b, b * np.log1p(np.where(small, 1.0, s)) / np.where(small, 1.0, s))        # b ln(1 + s)/s
    lim = np.where(small, 1.0, np.log1p(np.where(small, 1.0, s)) / np.where(small, 1.0, s))        # b → 0 の極限：ln(1 + s)/s
    return np.where(b > 0, -np.expm1(-ex) / np.where(b > 0, b, 1.0), lim)


def mu_cf(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 1.0 - 0.5 * (1.0 + b / a) * (1.0 - W_cf(a, b))


def lower(a, b):
    return 1.0 / (2.0 * (1.0 + np.maximum(a, b)))


def lower_fill(a, b):
    return 0.5 * (1.0 - b / a) + 0.5 * (1.0 + b / a) / (1.0 + a)


def sample(n, seed):
    """(a, b)：ν を 1e-4〜1e4 の対数で一様に。半分は満ちる側（a = ν、b = ν × U）、半分は空く側（b = ν、κ = b − a ∈ (0, min(1, b))、1 の近くを厚く）。a/b ≥ 1e-4。"""
    rng = np.random.default_rng(seed)
    nu = 10.0 ** rng.uniform(-4, 4, n)
    fill = rng.random(n) < 0.5
    u = rng.random(n)
    kmax = np.minimum(1.0, nu * (1.0 - 1e-4))
    near1 = rng.random(n) < 0.5
    kap = np.where(near1, kmax * (1.0 - 10.0 ** rng.uniform(-6, 0, n)), kmax * u)
    kap = np.clip(kap, 1e-12, kmax * (1.0 - 1e-6))
    a = np.where(fill, nu, nu - kap)
    b = np.where(fill, nu * u, nu)
    return a, b, fill


def model_rows(ratio, C):
    """模型の全ての段・全ての制御体積：(μ, 下限, ν, a, b)。流束の無い制御体積（a = b = 0）は除く。"""
    B = P125.get(32, ratio, 4, C)
    out = []
    for k in range(B.nc):
        st = P127.Step(B, k)
        mu = P147.margin(st.m0, st.m1, st.Fin, st.F)
        a, b = st.Fin / st.m0, st.F / st.m0
        mk = np.maximum(a, b) > 0
        out.append(np.c_[mu[mk], lower(a[mk], b[mk]), np.maximum(a, b)[mk], a[mk], b[mk]])
    return np.vstack(out)


TOOLS = {
    "K1": {"長さ": "該当しない：係数の式（乱数 2 万組）"},
    "K2": {"長さ": "該当しない：既知の答え"},
    "S1 感度": {"長さ": "該当しない：既知の違反"},
}

PRED = {
    "T0（定理 155-1 (i)：証明）`μ ≥ 1/(2(1 + ν))`、ν = max(F_in, F_out)/m₀": {
        "線": "乱数 100 万組（ν ∈ [1e-4, 1e4]。満ちる側・空く側、`m₁/m₀` が 0 に近い組を含む）：`μ × 2(1 + ν)` の最小 ≥ 1 − 1e-8",
        "見積もり": "120.1 節の証明（満ちる側：`μ ≥ W ≥ 1/(1 + a)`。空く側：`r ≤ 1 + b` なら `μ > 1/(2r)`、`r > 1 + b` なら `W ≥ (1 − e^{−b})/b` から）",
        "感度": "S1 感度",
        "時刻": "該当しない：係数の式",
        "退化": "無い（a/b ≥ 1e-4 に限った：出るだけの極限は、補題 147-1 の証明で μ ≥ ½）",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"場合": ["満ちる側", "空く側"]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：係数の不等式で読む（参照の解を使わない）",
        "切り方": "無い：全ての組で読む（切らない）",
    },
    "T1（定理 155-1 (ii)：証明）満ちる側（a ≥ b）では `μ ≥ ½(1 − b/a) + ½(1 + b/a)/(1 + a)`": {
        "線": "T0 と同じ乱数のうち、満ちる側の組：`μ − 下限` の最小 ≥ −1e-12",
        "見積もり": "`μ = ½(1 − b/a) + ½(1 + b/a)W` と `W ≥ 1/(1 + a)`",
        "感度": "S1 感度",
        "時刻": "該当しない：係数の式",
        "退化": "無い",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"場合": ["満ちる側"]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：係数の不等式で読む（参照の解を使わない）",
        "切り方": "無い：満ちる側の全ての組で読む（定理の前提そのもの）",
    },
    "T2（定理 155-1 (i) を、模型の段で）模型のどの段・どの制御体積でも、余裕は下限以上": {
        "線": "N = 32・a = 0・密度比 1e2・1e3・1e6 × C = 1/4・1/2・0.9 の 9 組の、全ての段・流束の在る全ての制御体積：`μ ÷ 下限` の最小 ≥ 1 − 1e-9",
        "見積もり": "定理 155-1 (i)。μ は台本 `482_147` の `margin`（係数の関数）で、下限は模型の質量・流束から",
        "感度": "S1 感度",
        "時刻": "全ての段",
        "退化": "無い",
        "床": 1e3,
        "型": [TYM],
        "固定": FIX,
        "軸": {"密度比": [1e2, 1e3, 1e6], "刻み": [0.25, 0.5, 0.9]},
        "最小": {TYM: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：係数の不等式で読む（参照の解を使わない）",
        "切り方": "無い：流束の在る全ての制御体積・全ての段で読む（流束の無い制御体積は、係数が定義の外）",
    },
    "T3（定理 155-1 (iii)：証明。段 1 の後に足した堅い行）空く側（b > a）で `b ≤ 1` なら `μ ≥ ½`": {
        "線": "T0 と同じ乱数のうち、空く側で b ≤ 1 の組：μ の最小 ≥ ½ − 1e-12",
        "見積もり": "`g(κ) = 1 − (1 − κ)^r` は凹で `g(0) = 0`：`κ ≤ 1/r` で `g(κ)/κ ≥ r g(1/r)`。`(1 − x)^{1/x} ≤ (1 − x)/(2 − x)`（`−ln y ≥ 1 − y` と `y ≥ ln(1 + y)` から）で `W ≥ r/(2r − 1)`",
        "感度": "S1 感度",
        "時刻": "該当しない：係数の式",
        "退化": "無い（a/b ≥ 1e-4 に限った：出るだけの極限は、補題 147-1 の証明で μ ≥ ½）",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"場合": ["空く側"]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：係数の不等式で読む（参照の解を使わない）",
        "切り方": "無い：空く側で b ≤ 1 の全ての組で読む（定理の前提そのもの）",
    },
}


def tools():
    ok = {}
    rng = np.random.default_rng(1)
    a = 10.0 ** rng.uniform(-3, np.log10(30.0), 20000)
    b = 10.0 ** rng.uniform(-3, np.log10(30.0), 20000)
    mk = (1.0 + a - b) >= 1e-3
    a, b = a[mk], b[mk]
    m0 = np.ones_like(a)
    d1 = float(np.abs(mu_cf(a, b) - P147.margin(m0, m0 + a - b, a, b)).max())
    ok["K1"] = d1 <= 1e-9
    print("(K1) 閉じた形の μ − 台本 `482_147` の `margin`（乱数 %d 組）：差の最大 %.1e  %s" % (len(a), d1, "当たり" if ok["K1"] else "外れ"))
    aa = np.array([0.5, 1.0, 4.0])
    d2 = max(float(np.abs(mu_cf(aa, aa) - (-np.expm1(-aa) / aa)).max()), float(np.abs(mu_cf(aa, 0 * aa) - 0.5 * (1 + np.log1p(aa) / aa)).max()))
    ok["K2"] = d2 <= 1e-13
    print("(K2) 既知の答え（a = b：`(1 − e^{−a})/a`、b = 0：`½(1 + ln(1 + a)/a)`）：差の最大 %.1e  %s" % (d2, "当たり" if ok["K2"] else "外れ"))
    s1 = float(mu_cf(99.0, 99.99) * (1.0 + 99.99))
    ok["S1 感度"] = s1 < 0.6
    print("(S1 感度) 成り立たない下限 `1/(1 + ν)` に対する比（(a, b) = (99, 99.99)）：%.3f（< 1：物差しが見る）  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    a, b, fill = sample(1000000, 7)
    mu = mu_cf(a, b)
    r0 = mu / lower(a, b)
    i0 = int(np.argmin(r0))
    res[keys[0]] = float(r0.min()) >= 1.0 - 1e-8
    print("    乱数 %d 組（満ちる側 %d・空く側 %d）：`μ × 2(1 + ν)` の最小 %.6f（a = %.4g、b = %.4g、`m₁/m₀` = %.2e）｜μ の最小 %.3e"
          % (len(a), int(fill.sum()), int((~fill).sum()), float(r0.min()), a[i0], b[i0], 1 + a[i0] - b[i0], float(mu.min())))
    print("T0：`μ ≥ 1/(2(1 + ν))`  %s" % ("当たり" if res[keys[0]] else "外れ"))
    d1 = mu[fill] - lower_fill(a[fill], b[fill])
    res[keys[1]] = float(d1.min()) >= -1e-12
    print("    満ちる側 %d 組：`μ − [½(1 − b/a) + ½(1 + b/a)/(1 + a)]` の最小 %.2e" % (int(fill.sum()), float(d1.min())))
    print("T1：満ちる側の下限  %s" % ("当たり" if res[keys[1]] else "外れ"))
    worst = np.inf
    for ratio in RATIOS:
        for C in CS:
            rw = model_rows(ratio, C)
            q = float((rw[:, 0] / rw[:, 1]).min())
            worst = min(worst, q)
            print("    密度比 %.0e・C = %-4g：`μ ÷ 下限` の最小 %.4f｜μ の最小 %.4f｜ν の最大 %.3e" % (ratio, C, q, float(rw[:, 0].min()), float(rw[:, 2].max())))
    res[keys[2]] = worst >= 1.0 - 1e-9
    print("T2：模型の段でも、余裕は下限以上  %s" % ("当たり" if res[keys[2]] else "外れ"))
    mk = (~fill) & (b <= 1.0)
    res[keys[3]] = float(mu[mk].min()) >= 0.5 - 1e-12
    j = int(np.argmin(np.where(mk, mu, np.inf)))
    print("    空く側で b ≤ 1 の %d 組：μ の最小 %.6f（a = %.4g、b = %.4g）｜比べる物：空く側で b > 1 の組の μ の最小 %.3e" % (int(mk.sum()), float(mu[mk].min()), a[j], b[j], float(mu[(~fill) & (b > 1.0)].min())))
    print("T3：空く側で b ≤ 1 なら μ ≥ ½  %s" % ("当たり" if res[keys[3]] else "外れ"))
    return res


def measure_sharp():
    """測るだけ：下限 (i) の鋭さ。空く側で `m₁/m₀ = 1e-6`、b = 1・10・1e2・1e3・1e4：`μ × 2(1 + ν)`。満ちる側 a = b：`μ(1 + a)`。"""
    for b in (1.0, 10.0, 1e2, 1e3, 1e4):
        kap = min(1.0, b) * (1.0 - 1e-6)
        print("    空く側 b = %-6g、`m₁/m₀` = %.1e：μ %.4e、`μ × 2(1 + ν)` %.4f｜a = b = %-6g：μ %.4e、`μ(1 + a)` %.4f"
              % (b, 1 - kap, float(mu_cf(b - kap, b)), float(mu_cf(b - kap, b) * 2 * (1 + b)), b, float(mu_cf(b, b)), float(mu_cf(b, b) * (1 + b))), flush=True)


def measure_model():
    """測るだけ：模型の段での、μ の最小を取る制御体積の (a, b) と、ν の最大を取る制御体積の μ。"""
    for ratio in RATIOS:
        for C in CS:
            rw = model_rows(ratio, C)
            i, j = int(np.argmin(rw[:, 0])), int(np.argmax(rw[:, 2]))
            print("    密度比 %.0e・C = %-4g：μ の最小 %.4f（a = %.3e、b = %.3e）｜ν の最大 %.3e の制御体積：μ = %.4f（a = %.3e、b = %.3e、満ちる側の下限 %.4f）"
                  % (ratio, C, rw[i, 0], rw[i, 3], rw[i, 4], rw[j, 2], rw[j, 0], rw[j, 3], rw[j, 4],
                     float(lower_fill(rw[j, 3], rw[j, 4])) if rw[j, 3] >= rw[j, 4] else float("nan")), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"sharp": measure_sharp, "model": measure_model}, PRED, TOOLS, __file__)
