"""#482 自選 順 140（#482 7483009207。行：G6）：102 節の (M) の、層の外（[遠]）に残る 2 次の成分の出所 ―― 切られたセルの残り（帯の 2 次の形）か、塊の端の切られていないセルの残り（線ごとの T の閉じ方）か。#518 の 105 節。門つき（`_template.entry11`）。
**方式（同一性）**：102 節と同じ（A の `prototypes/cutcell2d` を呼ぶだけ：切られたセルの帯は 2 次の形で CCD ではない。純相の内部は CCD から導いた作用素＝線ごとの T）。**新しい作り・直しは無い**：
  同じ問題（102.1 節）・同じ連立（(M)）を、**右辺だけ替えて解く**。
恒等式（105.1 節）：(M) の解 `φ_h` は `K_T φ_h = −f`。厳密解の点の値 `φ*` を入れた時の残り `ρ = K_T φ* + f`。⇒ **誤差 `e = φ_h − φ*` は `K_T e = −ρ`**（定数を除いて一意）。
  残りを、置き場所で分ける：`ρ = ρ_切 + ρ_縁 + ρ_近 + ρ_遠`
    ρ_切：切られたセル（帯の 2 次の形の残り。(C0)・(C1) と同じ値）
    ρ_縁：塊の縁のセル（切られたセルと面を共有する、切られていないセル）
    ρ_近：そのほかの、界面から 6 セル以内の切られていないセル（T の閉じ方の行が届く範囲）
    ρ_遠：そのほか（塊の中：内部の 4 次の残り）
  線形なので `e = e_切 + e_縁 + e_近 + e_遠`、`K_T e_X = −ρ_X`。**どの成分が [遠] の誤差を作るかを、成分ごとの [遠] の値で読む。**
  （成分ごとの右辺は、和が 0 でない：解きは、一様な分を引いて解く〔A の解きの作り〕。引く分の和は、全体の右辺の総和〔`h³`：102.2 節〕に等しい。）
道具の行（`--tools`）
  (K1) 恒等式の確かめ（N = 48）：成分の和 − 全体の誤差（102 節の `err("M")`）の最大 ≤ 1e-7（どちらも ÷ 解の最大。定数は [内部] の平均で引く）。
  (K2) 既に在る記録の再現（N = 80）：全体の誤差の [遠]・[近傍] が、102.2 節の値（6.610e-05・4.725e-03）と ±0.5 %。
  (K3) 置き場所の数：4 つの印が、部分セルを重なり・漏れなく分ける（N = 48・80）。
  (S1 感度) 物差しが、右辺の置き場所の違いを見る：既知の答え＝1 つのセル（[遠] の中）だけに右辺を置いた時、解は、そのセルで最大になる（N = 48）。
  (M0) 最小の組（印字。N = 48・80）：成分ごとの [近傍]・[内部]・[遠] の値。
見込み：下の PRED。**段 1（このコミット）は、恒等式 Z0 だけ。** 成分ごとの見込みは、M0 の後に、段 2 で固定する。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry11  # noqa: E402

_spec = importlib.util.spec_from_file_location("p137", os.path.join(_here, "482_137_cond10_new_check.py"))
P137 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P137)
SB = P137.SB
PARTS = ("切", "縁", "近", "遠")
NAMES = {"切": "切られたセル", "縁": "塊の縁のセル", "近": "ほかの、界面から 6 セル以内", "遠": "塊の中（6 セルより先）"}
TY = P137.TY
FIX = dict(P137.FIX, 腕="(M)", 置き場所の境="界面から 6 セル")
_PART = {}


def part_masks(cc):
    em = cc.edge_mask()
    k6 = cc.dist * cc.n <= 6.0
    return {"切": cc.cut, "縁": em, "近": (~cc.cut) & (~em) & k6, "遠": (~cc.cut) & (~em) & (~k6)}


def norm(cc, phi):
    return (phi - phi[cc.dist > P137.NEAR].mean()) / np.abs(cc.u).max()


def parts(n):
    """返す：(cc, {成分: 誤差の場（÷ 解の最大。定数は [内部] の平均で引く）}, 全体の誤差の場)。"""
    if n not in _PART:
        cc = P137.case(n)
        rho = cc.kt_apply(cc.u) + cc.f
        out = {}
        for k, mk in part_masks(cc).items():
            out[k] = norm(cc, SB._solve(cc.m, np.where(mk, rho, 0.0), None, "M")[0][0])
        _PART[n] = (cc, out, cc.err("M"))
    return _PART[n]


def regvals(cc, e):
    mk = cc.masks()
    return {k: float(np.abs(e[mk[k]]).max()) for k in ("近傍", "内部", "遠")}


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 48）"},
    "K2": {"長さ": "該当しない：静的（N = 80）"},
    "K3": {"長さ": "該当しない：幾何（N = 48・80）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 48）"},
    "M0": {"長さ": "該当しない：静的（N = 48・80。印字だけ）"},
}

PRED = {
    "Z0（恒等式）誤差は、残りの成分ごとの誤差の和（`K_T e = −ρ`、線形）": {
        "線": "102.1 節の問題・(M)・N = 80・112・144：成分の和 − 全体の誤差の最大（÷ 解の最大）≤ 1e-7",
        "見積もり": "`K_T φ_h = −f`、`ρ = K_T φ* + f` から `K_T(φ_h − φ*) = −ρ`。解きの止める線（相対 1e-12）と丸めの分を、線に入れた",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [80, 112, 144]},
        "最小": {TY: "該当しない：恒等式（道具の行 K1 で N = 48 を見る）"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
    },
}


def tools():
    ok = {}
    cc, pe, tot = parts(48)
    e1 = float(np.abs(sum(pe.values()) - tot).max())
    ok["K1"] = e1 <= 1e-7
    print("(K1) 成分の和 − 全体の誤差の最大（N = 48。÷ 解の最大）%.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    c80, _pe80, t80 = parts(80)
    rv = regvals(c80, t80)
    e2 = max(abs(rv["遠"] / 6.610e-05 - 1.0), abs(rv["近傍"] / 4.725e-03 - 1.0))
    ok["K2"] = e2 <= 5e-3
    print("(K2) 全体の誤差の [遠]・[近傍]（N = 80）− 102.2 節の値：相対の差の最大 %.1e  %s" % (e2, "当たり" if ok["K2"] else "外れ"))
    good = True
    cnt = []
    for c_ in (cc, c80):
        mk = part_masks(c_)
        tot_ = sum(m.astype(int) for m in mk.values())
        good = good and bool((tot_ == 1).all())
        cnt.append("・".join("%d" % int(m.sum()) for m in mk.values()))
    ok["K3"] = good
    print("(K3) 置き場所の印（切・縁・近・遠）の数：N = 48 で %s、N = 80 で %s。重なり・漏れなし  %s" % (cnt[0], cnt[1], "当たり" if good else "外れ"))
    j = int(np.argmax(np.where(cc.dist > P137.FAR, cc.dist, 0.0)))
    f1 = np.zeros(cc.m.nP)
    f1[j] = -1.0
    ph = SB._solve(cc.m, f1, None, "M")[0][0]
    ok["S1 感度"] = int(np.argmax(ph)) == j
    print("(S1 感度) 1 つのセル（[遠] の中）だけに右辺を置いた時、解の最大はそのセル：%s  %s" % (int(np.argmax(ph)) == j, "当たり" if ok["S1 感度"] else "外れ"))
    m0_print((48, 80))
    ok["M0"] = True
    return ok


def m0_print(ns):
    print("(M0) 残りの置き場所ごとの、誤差の成分（(M)。L∞ ÷ 解の最大）")
    for k in PARTS:
        rr = [regvals(parts(n)[0], parts(n)[1][k]) for n in ns]
        print("      e_%s（%s）：%s" % (k, NAMES[k], "｜".join("[%s] %s（傾き %s）" % (rg, "・".join("%.3e" % r[rg] for r in rr), "・".join("%.2f" % slope(rr[i][rg], rr[i + 1][rg], ns[i], ns[i + 1]) for i in range(len(ns) - 1))) for rg in ("近傍", "内部", "遠"))), flush=True)
    rr = [regvals(parts(n)[0], parts(n)[2]) for n in ns]
    print("      全体：%s" % "｜".join("[%s] %s" % (rg, "・".join("%.3e" % r[rg] for r in rr)) for rg in ("近傍", "内部", "遠")), flush=True)


def main():
    keys = list(PRED)
    hit = True
    for n in (80, 112, 144):
        cc, pe, tot = parts(n)
        v = float(np.abs(sum(pe.values()) - tot).max())
        hit = hit and v <= 1e-7
        print("    N = %d：成分の和 − 全体の誤差の最大 %.1e" % (n, v))
    print("Z0：誤差 ＝ 成分の和  %s" % ("当たり" if hit else "外れ"))
    return {keys[0]: hit}


if __name__ == "__main__":
    entry11(tools, main, {}, PRED, TOOLS, __file__)
