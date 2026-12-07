"""#482 順 130（B 7470793905、#145 の B 7470789413 の 3 の (i)。行：G2）：形 P ＋ 帯だけの小区間の圧力（形 Ploc）の、小区間の数 q と帯の幅 w の決め方。#518 の 95 節。門つき（`_template.entry10`）。
**模型まで。採用の提案ではない。凍結した形（時間の重みを含む）には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物：**CCD ではない**。
規則 R（**読む前に固定。結果の升目に合わせて選ばない**）
  小区間の数：`q(密度比) = 2^⌈log₂(κ C₀ √密度比)⌉`（1 以上）、`κ = 2`、`C₀ = 1/4`（実用の刻みの、いちばん粗い値）。密度比 10・30・100・300・1e3 で q = 2・4・8・16・16。刻み C・帯の位置 a には依らせない。
  帯の幅：`w = 2`（そのステップの間に体積率が変わるセルから ±2 個。帯の位置は、この「変わるセル」の取り方で入る）。
  **規則の出所（1 行）**：a = 0 の記録だけ（91.3・93.3 節：形 P の低下の底は `C √密度比 ≈ 0.8` に在り、要る小区間は密度比 100 で 2・1e3 で 8。帯は ±2 個で、全体で解く形と同じ：93.3 節）に、
    小区間の刻み `C₀/q` が底の半分以下になる安全率（κ = 2）を掛けた物。**a = 2/3 の升目の結果（94.3 節）は、規則を決めるのに使っていない**（外れた升目を見て q を上げた、という形にしない為）。
読む物：12 升目（擾乱 L・S × a = 0・2/3 × 密度比 10・100・1e3）の、比 2 つと、E の仕様の語（#145 7467077018）。(c-2) で外れた升目（密度比 1e3・L・a = 2/3）が、規則の下で届くか。
  届かない時の切り分け（測るだけ）：その升目で、q を 8〜64、帯を ±2・±4・全体に振る。「q・w を上げれば届く（決め方の側）」か、「上げても届かない（形の限り）」か。
道具の行（`--tools`）
  (K1) 既に在る記録の再現：規則の密度比 100（q = 8・w = 2）の 4 升目の比が、94.3 節の形 Ploc(8, 2) の値（3.66・3.56／3.97・3.99／3.94・3.46／3.94・3.98）と ±0.01。
  (K2) 規則の値：密度比 10・30・100・300・1e3 の q が 2・4・8・16・16。帯 ＝ 全てのセル（w = 16）の形が、a = 0 で 91 節の形 Pπ(q) に一致（密度比 100・C = 1/4・q = 4：差 ≤ 丸めの線 × q）。
  (S1 感度)・(S2 感度)：`482_128` と同じ。
  (M0) 最小の組（印字）：**密度比 30（q = 4）・300（q = 16）**（読む 12 升目の外の密度比。低下の在る範囲）の 8 升目。比・語・1 ステップのノルム。
見込み：下の PRED。**段 1（9662751）は、補題の見込み Q0 だけ。段 2（このコミット）で、M0（密度比 30・300）の後に、12 升目の見込み Q1・Q2 を足して固定した。規則 R は、段 1 のまま（変えていない）。**
  見込みを置かない升目：密度比 10・L・a = 2/3（規則の q = 2）。q = 2 で折れがステップの中に在る配置の記録が無い（形 P〔q = 1〕は 2.24・4.46、q = 8 は 3.93・3.84：その間）。

実行の記録
  2026-12-07 段 1（9662751）`--tools`（16 秒）：4 行とも当たり。K1：94.3 節との差の最大 0.005。K2：q = [2, 4, 8, 16, 16]、帯 ＝ 全体 − 形 Pπ(4) の差 1.9e-14。S1 1.92、S2 +2.604。
    M0（規則 R。比 2 つ〔相乗平均・開き・語〕｜逐次の差）
      密度比 30（q = 4）：L・a = 0：3.74・3.81〔3.77・1.02・当たり〕｜1.487e-03・3.981e-04・1.045e-04。S・a = 0：3.97・3.99〔当たり〕｜1.602e-03・4.039e-04・1.012e-04。
                          L・a = 2/3：5.03・3.29〔4.07・1.53・当たり〕｜1.194e-03・2.374e-04・7.210e-05。S・a = 2/3：3.91・3.97〔当たり〕｜1.546e-03・3.957e-04・9.966e-05。ノルム − 1：+2.2e-16・+0.0。
      密度比 300（q = 16）：L・a = 0：3.92・3.69〔3.80・1.06・当たり〕｜9.364e-04・2.389e-04・6.474e-05。S・a = 0：3.98・3.99〔当たり〕｜1.580e-03・3.973e-04・9.952e-05。
                          L・a = 2/3：4.30・3.04〔3.61・1.42・当たり〕｜6.123e-04・1.425e-04・4.693e-05。S・a = 2/3：3.96・3.98〔当たり〕｜1.423e-03・3.593e-04・9.024e-05。ノルム − 1：+3.6e-15・+3.6e-15。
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
from _template import entry10, rlab  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PCS = _load("pcs", "482_c_band_book_spec.py")
P129, P128, P127 = PCS.P129, PCS.P128, PCS.P127
tol, CP, A23, word, getA = PCS.tol, PCS.CP, PCS.A23, PCS.word, PCS.getA
KAPPA, C0, WR = 2.0, 0.25, 2
TY = "帯の並進の模型（拘束つき・提供側。形 Ploc(q, w)：小区間の数と帯の幅を規則 R で決める）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・平らな帯）", "格子": "N = 32（固定）", "波数": "m = 4", "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形（L・S）",
       "読む時刻": "帯が 1 セル進んだ時刻", "刻み": "C = 1/4〜1/32", "規則": "q = 2^⌈log₂(2 × 1/4 × √密度比)⌉、w = 2"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4〜1/32、1 セル（4 升目）"},
    "K2": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 30・300、C = 1/4〜1/32（印字だけ）"},
}

PRED = {
    "Q0（補題 129-1）規則 R で決めた形 Ploc(q, 2) の 1 ステップは、質量のノルムを増やさない": {
        "線": "N = 32・密度比 30・300・1e3（q = 4・16・16）、a = 0・2/3、C = 1/4・1/16、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` の q 倍以下",
        "見積もり": "補題 129-1（93.2 節）と、流束で重みを付けた時間平均の形（94.1 節）：小区間の数に依らない。q = 8 では、密度比 1e6 まで +1.6e-15 以下（94.2 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 形="Ploc(q(密度比), 2)"),
        "軸": {"密度比": [30.0, 1e3], "a": [0.0, 0.6667]},
        "最小": {TY: "該当しない：見積もりではなく、補題"},
    },
    "Q1 規則 R の下で、滑らかな擾乱の 6 升目と、縁の近くの擾乱・a = 0 の 3 升目（計 9 升目）は、当たり": {
        "線": "N = 32・規則 R（密度比 10・100・1e3 で q = 2・8・16、w = 2）：擾乱 S の 6 升目（a = 0・2/3）と、擾乱 L・a = 0 の 3 升目の語（E の仕様）が、9 つとも「当たり」",
        "見積もり": "M0：密度比 30・300 の、同じ型の 6 升目は全て当たり（S：3.91〜3.99、L・a = 0：3.74・3.81／3.92・3.69）。94.3 節：密度比 100（q = 8）は 4 升目とも当たり。93.3 節：密度比 1e3・a = 0・L の Ploc(16, 2) は 4.04・3.94",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない（語が「読めない（退化）」になる）",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 升目="S の 6 つと、L・a = 0 の 3 つ"),
        "軸": {"密度比": [10.0, 100.0, 1e3]},
        "最小": {TY: {"組": "M0：密度比 30・300 の、同じ型の 6 升目（読む量〔a = 0 は小さい方の比、a = 2/3 は相乗平均〕の最小：密度比 300・L・a = 0）", "値": 3.69, "式": 3.69, "軸の値": {"密度比": [30.0, 300.0]}}},
    },
    "Q2 (c-2) で外れた升目（密度比 1e3・縁の近くの擾乱・a = 2/3）は、規則 R（q = 16）でも、線に届かない": {
        "線": "N = 32・密度比 1e3・擾乱 L・a = 2/3・形 Ploc(16, 2)：語が「外れ」（開き ≤ 2.0 で、相乗平均 < 3.3）",
        "見積もり": "94.3 節：q = 8 で 2.99・2.99。a = 0 では、q を 8 → 16 にした時の上がり方は、相乗平均で +0.13 の程度（91.3 節：3.98・3.82 → 4.06・4.01）。M0：密度比 300・q = 16 で 4.30・3.04〔3.61〕："
                    "密度比 1e3 では、それより低いと見る（2.99 + 0.1〜0.2 の見当で 3.1〜3.2）。**式は持っていない**",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 升目="L・a = 2/3", 形="Ploc(16, 2)"),
        "軸": {"位相": ["1/3", "2/3"]},
        "最小": {TY: {"組": "M0：密度比 30・300、L・a = 2/3（相乗平均。密度比 300）", "値": 3.61, "式": 3.61, "軸の値": {"位相": ["1/3", "2/3"]}}},
    },
}


# ---------------------------------------------------------------- 規則と、形
def q_rule(ratio):
    return max(1, 2 ** int(math.ceil(math.log2(KAPPA * C0 * math.sqrt(ratio)) - 1e-12)))


def gmap(ratio, C, a, k, q, w):
    B = getA(ratio, C, a)
    T = PCS.p_loc_g(B, getA(ratio, C / q, a), k, q, w)
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * T / s0[None, :]


_SOL = {}


def march(ratio, C, a, ic, q, w):
    key = (ratio, C, a, ic, q, w)
    if key not in _SOL:
        B = getA(ratio, C, a)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = gmap(ratio, C, a, k, q, w) @ g
        _SOL[key] = B.Sb @ g / n0
    return _SOL[key]


def seqd(ratio, a, ic, q, w):
    xs = [march(ratio, C, a, ic, q, w) for C in CP]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]


def norm_max(ratio, C, a, q, w):
    return max(float(np.linalg.norm(gmap(ratio, C, a, k, q, w), 2)) for k in range(getA(ratio, C, a).nc))


CELLS = PCS.CELLS                                                          # (ic, a)：L・a = 0、S・a = 0、L・a = 2/3、S・a = 2/3


def cell_row(ratio, ic, a, q, w, tag=""):
    d = seqd(ratio, a, ic, q, w)
    r1, r2 = d[0] / d[1], d[1] / d[2]
    wd = word(r1, r2, a, d)
    print("%s密度比 %.0e・擾乱 %s・a = %s・形 Ploc(%d, %s)：比 %s（相乗平均 %.2f、開き %.2f：%s）｜逐次の差 %s"
          % (tag, ratio, ic, "0" if a == 0 else "2/3", q, "全体" if w >= 16 else str(w), rlab(CP, d), math.sqrt(r1 * r2), max(r1, r2) / min(r1, r2), wd, "・".join("%.3e" % x for x in d)))
    return r1, r2, wd, d


def rule_table(ratio, tag=""):
    q = q_rule(ratio)
    return {(ic, a): cell_row(ratio, ic, a, q, WR, tag) for ic, a in CELLS}


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    rec = {("L", 0.0): (3.66, 3.56), ("S", 0.0): (3.97, 3.99), ("L", A23): (3.94, 3.46), ("S", A23): (3.94, 3.98)}
    tb = rule_table(100.0, "(K1) ")
    e1 = max(max(abs(tb[c][0] - v[0]), abs(tb[c][1] - v[1])) for c, v in rec.items())
    ok["K1"] = e1 <= 0.01 and q_rule(100.0) == 8
    print("(K1) 規則の密度比 100（q = %d・w = %d）の 4 升目 − 94.3 節の形 Ploc(8, 2) の比：差の最大 %.3f  %s" % (q_rule(100.0), WR, e1, "当たり" if ok["K1"] else "外れ"))
    qs = [q_rule(r) for r in (10.0, 30.0, 100.0, 300.0, 1e3)]
    B = getA(100.0, 0.25)
    e2 = max(float(np.abs(PCS.p_loc_g(B, getA(100.0, 0.25 / 4), k, 4, 16) - P128.umap(B, k, "Ppi", 4)).max()) for k in range(B.nc))
    ok["K2"] = qs == [2, 4, 8, 16, 16] and e2 <= 4 * tol(100.0)
    print("(K2) 規則の q（密度比 10・30・100・300・1e3）：%s。帯 ＝ 全てのセル（w = 16）− 形 Pπ(4) の写像の差 %.1e  %s" % (qs, e2, "当たり" if ok["K2"] else "外れ"))
    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nbad = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nbad >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nbad, "当たり" if ok["S2 感度"] else "外れ"))
    for ratio in (30.0, 300.0):
        rule_table(ratio, "(M0) ")
        print("(M0) 密度比 %.0e（q = %d）：1 ステップのノルムの最大 − 1（C = 1/4）：a = 0 %+.1e、a = 2/3 %+.1e"
              % (ratio, q_rule(ratio), norm_max(ratio, 0.25, 0.0, q_rule(ratio), WR) - 1, norm_max(ratio, 0.25, A23, q_rule(ratio), WR) - 1))
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for ratio in (30.0, 300.0, 1e3):
        q = q_rule(ratio)
        wv = max(norm_max(ratio, C, a, q, WR) - 1.0 for C in (0.25, 0.0625) for a in (0.0, A23)) / q
        hit = hit and wv <= tol(ratio)
        rows.append("%.0e（q = %d）：%+.1e（線 %.1e）" % (ratio, q, wv, tol(ratio)))
    print("Q0：規則 R の形の 1 ステップの質量のノルムの最大 − 1（÷ q。a = 0・2/3、C = 1/4・1/16）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    tabs = {ratio: rule_table(ratio, "    ") for ratio in (10.0, 100.0, 1e3)}
    cnt = {"当たり": 0, "読めない": 0, "外れ": 0}
    for tb in tabs.values():
        for (_r1, _r2, wd, _d) in tb.values():
            cnt["読めない" if wd.startswith("読めない") else wd] += 1
    print("    規則 R の 12 升目：当たり %d・読めない %d・外れ %d" % (cnt["当たり"], cnt["読めない"], cnt["外れ"]))
    nine = [tabs[r][c][2] for r in tabs for c in CELLS if not (c[0] == "L" and c[1] != 0.0)]
    hit = len(nine) == 9 and all(w_ == "当たり" for w_ in nine)
    print("Q1：S の 6 升目と、L・a = 0 の 3 升目の語：%s  %s" % ("・".join(nine), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    r1, r2, wd, _d = tabs[1e3][("L", A23)]
    hit = wd == "外れ"
    print("Q2：密度比 1e3・L・a = 2/3・形 Ploc(16, 2)：%.2f・%.2f（相乗平均 %.2f）：%s  %s" % (r1, r2, math.sqrt(r1 * r2), wd, "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    return res


def measure_diag():
    """測るだけ（見込みは置いていない）：密度比 1e3・L・a = 2/3 の升目で、小区間の数 q（8〜64）と帯の幅 w（±2・±4・全体）を振る。「決め方の側」か「形の限り」かの切り分け。"""
    for w in (2, 4, 16):
        for q in (8, 16, 32, 64):
            cell_row(1e3, "L", A23, q, w)


def measure_low():
    """測るだけ：密度比 10・L・a = 2/3 の升目で、q = 2（規則）・4・8。密度比 100・L・a = 2/3 で、q = 8（規則）・16・32。"""
    for q in (2, 4, 8):
        cell_row(10.0, "L", A23, q, WR)
    for q in (8, 16, 32):
        cell_row(100.0, "L", A23, q, WR)


if __name__ == "__main__":
    entry10(tools, main, {"diag": measure_diag, "low": measure_low}, PRED, TOOLS, __file__)
