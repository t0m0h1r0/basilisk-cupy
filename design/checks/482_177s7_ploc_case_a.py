"""#482 順 177 の段 7（B の 1 行：#482 7672274873 の測りへの足し。行：G2・G7）：案 A の切り方（事象の時刻を小区間の端に入れ、質量の割合 (1 + δ) で切る）を、
**帯だけの小さい系の形（形 Ploc：小区間ごとの圧力は、界面の ±w セルの帯だけで解く。全体の圧力の解きは、1 ステップに 2 回のまま）**に当てた時の次数。門つき（`_template.entry12`）。
`design/482_177_cross_check.md` の 177.9 節。部品は `482_177_cross_check.py`（`step_points`・`mass_at`・`flux_between`・`pi_gen`・`get_a`・`x0_col`）と `482_c_band_book_spec.py`（`p_loc_g`・`band_rows_g`）を読み込む。
台本を分けた理由：`482_177_cross_check.py` の道具の行が、段 6（密度比 1e4 の参照）で重くなった為（門が、行ごとに通る）。
**方式（同一性）**：流すのは、既に在る帯の並進の模型（N = 32・粘性 0・平らで格子にそろう帯・提供側・拘束つき。格子・質量・発散は、試作の MAC・VOF を読んだ物）。新しい模型は作っていない。
  形 Ploc は、#518 の 94.1 節の式（`p_loc_g`）の、小区間の幅を等分でなくした版（外の圧力の力は、ステップの間 一定：小区間 j には、幅 `w_j` を掛けた力積）。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない（試作の升目 #590・#591 の形に、切り方だけを替えた、模型の上の物）。** 採用の提案ではない。
配置：密度比 1e3・提供側・帯の幅 w = 2（順 130 の規則 R と同じ）。(a) 帯の位置 0（事象はステップの境）：擾乱 L・S。(b) 帯の位置 k/7（k = 1…6：事象はステップの途中）の 6 つの 2 乗平均：擾乱 L・S・L14
  （L14 ＝ L の式で、節点の列 14：満ち始める軽い制御体積の上。段 6 の擾乱）。誤差 ＝ 同じ配置の、共通の参照（提供側の中点則・小区間なし・C = 1/8192：別の族）との差。`d_ref` ＝ C = 1/4096 との差。
  次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。並べる形：全体の形 Pπ + 案 A（δ = 1）／帯だけの形 Ploc + 案 A（δ = 1）／Ploc + 事象だけ／Ploc + 等分 16（規則 R の数）。
**読み方・打ち切りの条件（流す前に固定）**
  (ユ) Ploc + 案 A（δ = 1・w = 2）の次数が、5 升目（(a) の L・S、(b) の L・S・L14）の全てで 1.7 以上なら：「案 A の切り方は、帯だけの形（全体の圧力の解きは 1 ステップに 2 回）でも、次数を保つ
       （この模型・密度比 1e3・帯の幅 ±2）」。1.7 未満の升目が在れば、その升目を並べて「その升目では、保たない」。次数に使う誤差が `3 × d_ref` より小さい升目は「読めない（参照）」（どちらとも書かない）。
       並べるだけ（線は無い）：帯に限って変わる分 ＝ Ploc + 案 A の誤差 ÷ 全体の形 Pπ + 案 A の誤差（C = 1/4・1/16）。Ploc + 事象だけ・Ploc + 等分 16 の次数。1 ステップの小区間の数。
       〔見積もり（線ではない）：順 130 の記録で、Ploc(16, 2) は、密度比 1e3・帯の位置 0・2/3 で「当たり」（逐次の差の比の相乗平均 3.8 前後）。切り方を案 A に替えても、同じ程度、と見ている。確かめていない。〕
  (ヨ) 見込み P1（外れたら、結論を出さない：台本か、補題の延ばし方の誤り）。取り直しは、しない。道具の行が外れたら、流さずに止めて、開示。
道具の行（`--tools`）
  (T1) 等分の時、この台本の `loc_gen` ＝ 既に在る `p_loc_g`（#518 の 94.1 節の式。小区間の質量・流束は、細かい刻みの模型から）：帯の位置 0・2/3、密度比 100、C = 1/4、q = 8・w = 2、全てのステップ
       （差 ÷ 大きさ ≤ 1e-9：見積もり：質量の式と模型の質量の差 1e-15 × 密度比 × 解きの条件）。
  (T2) 帯を全てのセルにした時（w = 16）、`loc_gen` ＝ 全体の形 `pi_gen`（案 A の切り方・帯の位置 3/7・密度比 1e3・C = 1/4・全てのステップ。差 ÷ 大きさ ≤ 1e-8）。
  (T3) この台本の道具（走らせ方・参照）が、記録を再現：帯の位置 0・擾乱 L・全体の形 Pπ + 案 A（δ = 1）の誤差 1.206e-03・2.971e-04・7.532e-05・2.009e-05（差 ÷ 値 ≤ 2e-3）。
  (S1 感度) 帯を空にすると（w < 0：外の圧力だけ ＝ 形 P の圧力）、案 A の切り方の `loc_gen` は、全体の形 `pi_gen` と違う（帯の位置 0・密度比 1e3・C = 1/4・最初のステップ：差 ÷ 大きさ ≥ 1e-4）。
  (S2 感度) 既知の違反：終わりの射影を、質量を入れない射影に替えると、1 ステップのノルムが 1 を超える（≥ 1 + 1e-3）。
見込み：P1（Ploc + 案 A の 1 ステップは、質量のノルムを増やさない）。ほかは測るだけの行 `loca`：(ユ) で読む。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M177 = _load("m177_s7", "482_177_cross_check.py")
PCS = M177.pc()
P176 = M177.P176
CS = M177.CS
APOS = M177.APOS
WB = 2
CREF = 1.0 / 8192


def loc_gen(B, k, ths, w, bad=False):
    """形 Ploc の 1 ステップ（小区間の端 ths：等分でなくてよい。帯 ＝ 質量が変わるセルの ±w。w < 0：帯は空）。返す T（u₁ = T u₀）。`p_loc_g` の、幅の重みつきの版。"""
    n, nz, Z, D = B.n, 4 * B.n, B.Z, B.D
    q = len(ths) - 1
    R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))
    ms = [M177.mass_at(B, k + t) for t in ths]
    Fs = [M177.flux_between(B, ms[j], ms[j + 1], ths[j + 1] - ths[j]) for j in range(q)]
    Fins = [R @ F for F in Fs]
    Fin_tot = sum(Fins)
    rows = PCS.band_rows_g(B, k, w) if w >= 0 else np.zeros(2 * n, bool)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))
    Au, Ac, Af = (np.zeros((nz, nz)) for _ in range(3))
    Bu, Bc, Bf = (np.zeros((nz, nz)) for _ in range(3))
    for j in range(q):
        wj = ths[j + 1] - ths[j]
        W, _W2, X = PCS.coef(ms[j], ms[j + 1], Fins[j], Fs[j])
        K = (ZB.T / X[None, :]) @ ZB
        Yu = np.linalg.solve(K, ZB.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, ZB.T * ((1.0 - W) / X)[None, :])
        Yf = -np.linalg.solve(K, ZB.T) * wj                                 # 外の力の、この小区間の力積（幅 wj）
        Vu, Vc, Vf = ZB @ Yu @ Uu, ZB @ (Yu @ Uc + Yc), ZB @ (Yu @ Uf + Yf)
        Au, Ac, Af = Au + Vu * wj, Ac + Vc * wj, Af + Vf * wj
        Bu, Bc, Bf = Bu + Fs[j][:, None] * Vu, Bc + Fs[j][:, None] * Vc, Bf + Fs[j][:, None] * Vf
        Pj = ZB @ np.linalg.solve((ZB.T * ms[j + 1][None, :]) @ ZB, ZB.T)
        Uu, Uc, Uf = (Pj @ (ms[j][:, None] * Uu - Fs[j][:, None] * Vu),
                      Pj @ (ms[j][:, None] * Uc + np.diag(Fins[j]) - Fs[j][:, None] * Vc),
                      Pj @ (ms[j][:, None] * Uf - Fs[j][:, None] * Vf - I * wj))
    Rc = lambda Mx: (R @ Mx) / Fin_tot[:, None]                              # noqa: E731
    Sc = np.linalg.inv(I - Rc(Bc))
    Cu, Cf = Sc @ Rc(Bu), Sc @ Rc(Bf)
    Mu, Mf = Au + Ac @ Cu, Af + Ac @ Cf
    if Do.shape[0]:
        Pb = -np.linalg.lstsq(Do @ Mf @ Do.T, Do @ Mu, rcond=1e-12)[0]
        Fm = Do.T @ Pb
    else:
        Fm = np.zeros((nz, nz))
    uq = Uu + Uc @ (Cu + Cf @ Fm) + Uf @ Fm
    if bad:
        return Z @ (Z.T @ uq)
    return Z @ np.linalg.solve((Z.T * ms[q][None, :]) @ Z, (Z.T * ms[q][None, :]) @ uq)


def gmap(B, k, glob, kind, par, w=WB, bad=False):
    ths = M177.step_points(B, k, kind, par)
    T = M177.pi_gen(B, k, ths) if glob else loc_gen(B, k, ths, w, bad)
    s0, s1 = np.sqrt(M177.mass_at(B, k)), np.sqrt(M177.mass_at(B, k + 1))
    return s1[:, None] * T / s0[None, :]


def x0_of(B, ic):
    return M177.x0_col(B, 14) if ic == "L14" else B.x0(ic)


FORMS = (("全体 Pπ + 案 A δ=1", (True, "A", 1.0)), ("Ploc + 案 A δ=1", (False, "A", 1.0)), ("Ploc + 事象だけ", (False, "E", None)), ("Ploc + 等分 16", (False, "U", 16)))


def job(arg):
    ratio, a, ics = arg
    out = {}
    refs = {}
    for cref in (CREF, 2.0 * CREF):
        B = M177.get_a(ratio, cref, a)
        one = np.array([0.0, 1.0])
        gs = {ic: np.sqrt(B.mass(0)) * x0_of(B, ic) for ic in ics}
        n0 = {ic: float(np.linalg.norm(gs[ic])) for ic in ics}
        for k in range(B.nc):
            G = P176.band_mid(B, k, one, 1.0)
            for ic in ics:
                gs[ic] = G @ gs[ic]
        refs[cref] = {ic: gs[ic] / n0[ic] for ic in ics}
        M177._BA.clear()
    for ic in ics:
        out[(ic, "dref")] = float(np.linalg.norm(refs[CREF][ic] - refs[2.0 * CREF][ic]))
    for nm, (glob, kind, par) in FORMS:
        es = {ic: [] for ic in ics}
        cn = []
        for C in CS:
            B = M177.get_a(ratio, C, a)
            gs = {ic: np.sqrt(B.mass(0)) * x0_of(B, ic) for ic in ics}
            n0 = {ic: float(np.linalg.norm(gs[ic])) for ic in ics}
            c = 0
            for k in range(B.nc):
                G = gmap(B, k, glob, kind, par)
                c += len(M177.step_points(B, k, kind, par)) - 1
                for ic in ics:
                    gs[ic] = G @ gs[ic]
            cn.append(c / B.nc)
            for ic in ics:
                es[ic].append(float(np.linalg.norm(gs[ic] / n0[ic] - refs[CREF][ic])))
        for ic in ics:
            out[(ic, nm)] = es[ic]
        out[("数", nm)] = cn
    return (ratio, a), out


def many(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(7, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(job, args, chunksize=1))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def order(e):
    return math.log(e[0] / e[2]) / (2.0 * math.log(2.0)) if min(e[0], e[2]) > 0 else float("nan")


TOOLS = {
    "T1": {"長さ": "N = 32、密度比 100、帯の位置 0・2/3、C = 1/4、q = 8・w = 2、全てのステップ"},
    "T2": {"長さ": "N = 32、密度比 1e3、帯の位置 3/7、C = 1/4、全てのステップ"},
    "T3": {"長さ": "N = 32、密度比 1e3、帯の位置 0、C = 1/4〜1/32、1 セル（参照 C = 1/8192）"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、帯の位置 0、C = 1/4、最初のステップ"},
    "S2 感度": {"長さ": "N = 32、密度比 100、帯の位置 0、C = 1/4、全てのステップ"},
}

TY = "帯の並進の模型（拘束つき・提供側。形 Ploc〔帯の幅 ±2〕の小区間を、案 A の切り方〔事象を端に・質量の割合 δ〕にした形）"

PRED = {
    "P1（補題 129-1 の延ばし：小区間の幅を等分でなくしても、収支の式は同じ、と見ている。証明は書いていない）形 Ploc + 案 A の 1 ステップは、質量のノルムを増やさない": {
        "線": "密度比 1e2・1e3・1e6、帯の位置 0・3/7、C = 1/4・1/16、δ = 1・1/2、w = 2：全てのステップで、`g = √m u` の上の写像の 2-ノルム − 1 ≤ 1e-8",
        "見積もり": "補題 129-1（等分の形 Ploc のノルム）の収支は、小区間ごとの式の和：幅 w_j を掛けても同じ形（順 176 の補題 176-1 と同じ延ばし）。丸めは、密度比 1e6 × 2e-16 ＝ 2e-10 の程度",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの量）",
        "退化": "無い",
        "床": "該当しない：不等式の確かめ",
        "型": [TY],
        "固定": {"格子": "N = 32", "帯": "幅 N/4・U = (1, 0)・平ら", "運ぶ値": "提供側", "粘性": "0", "帯の幅": "±2"},
        "軸": {"密度比": [1e2, 1e6], "帯の位置": [0, 1]},
        "最小": {TY: "該当しない：見積もりではなく、補題の延ばし（証明は書いていない）"},
        "参照": "無い：ノルムそのもの",
        "切り方": "無い：全ての制御体積",
    },
}


def tools():
    ok = {}
    w = 0.0
    for a in (0.0, 2.0 / 3.0):
        B = M177.get_a(100.0, 0.25, a)
        Bq = M177.get_a(100.0, 0.25 / 8, a)
        for k in range(B.nc):
            T0 = PCS.p_loc_g(B, Bq, k, 8, WB)
            w = max(w, float(np.abs(loc_gen(B, k, np.linspace(0.0, 1.0, 9), WB) - T0).max() / np.abs(T0).max()))
    ok["T1"] = w <= 1e-9
    print("(T1) 等分 8・w = 2：`loc_gen` − `p_loc_g`（÷ 大きさ）の最大 %.1e  %s" % (w, "当たり" if ok["T1"] else "外れ"))
    B = M177.get_a(1e3, 0.25, 3.0 / 7.0)
    w = 0.0
    for k in range(B.nc):
        ths = M177.step_points(B, k, "A", 1.0)
        Tg = M177.pi_gen(B, k, ths)
        w = max(w, float(np.abs(loc_gen(B, k, ths, 16) - Tg).max() / np.abs(Tg).max()))
    ok["T2"] = w <= 1e-8
    print("(T2) 帯 ＝ 全てのセル・案 A の切り方：`loc_gen` − `pi_gen`（÷ 大きさ）の最大 %.1e  %s" % (w, "当たり" if ok["T2"] else "外れ"))
    r = many([(1e3, 0.0, ("L",))])[(1e3, 0.0)]
    e = r[("L", "全体 Pπ + 案 A δ=1")]
    rec = (1.206e-03, 2.971e-04, 7.532e-05, 2.009e-05)
    w = max(abs(x - y) / y for x, y in zip(e, rec))
    ok["T3"] = w <= 2e-3
    print("(T3) 帯の位置 0・L・全体 Pπ + 案 A の誤差 %s（記録との差 ÷ 値 の最大 %.1e）  %s" % ("・".join("%.3e" % x for x in e), w, "当たり" if ok["T3"] else "外れ"))
    B = M177.get_a(1e3, 0.25, 0.0)
    ths = M177.step_points(B, 0, "A", 1.0)
    Tg = M177.pi_gen(B, 0, ths)
    v = float(np.abs(loc_gen(B, 0, ths, -1) - Tg).max() / np.abs(Tg).max())
    ok["S1 感度"] = v >= 1e-4
    print("(S1 感度) 帯が空・案 A の切り方：`loc_gen` − `pi_gen`（÷ 大きさ）%.1e  %s" % (v, "当たり" if ok["S1 感度"] else "外れ"))
    B = M177.get_a(100.0, 0.25, 0.0)
    v = max(float(np.linalg.norm(gmap(B, k, False, "A", 1.0, WB, bad=True), 2)) for k in range(B.nc)) - 1.0
    ok["S2 感度"] = v >= 1e-3
    print("(S2 感度) 質量を入れない射影：1 ステップのノルム − 1 の最大 %+.3e  %s" % (v, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


def main():
    worst = -1.0
    for ratio in (1e2, 1e3, 1e6):
        for a in (0.0, 3.0 / 7.0):
            for C in (0.25, 0.0625):
                B = M177.get_a(ratio, C, a)
                for dl in (1.0, 0.5):
                    v = max(float(np.linalg.norm(gmap(B, k, False, "A", dl), 2)) for k in range(B.nc)) - 1.0
                    worst = max(worst, v)
                    print("    密度比 %-6g 帯の位置 %.4f  C = %-7g δ = %-4g：ノルム − 1 の最大 %+.2e" % (ratio, a, C, dl, v), flush=True)
    hit = worst <= 1e-8
    print("P1：形 Ploc + 案 A の 1 ステップのノルム − 1 の最大 %+.2e（線 1e-8）  %s" % (worst, "当たり" if hit else "外れ"))
    return {list(PRED)[0]: bool(hit)}


def _row(label, dr, per, cn, base):
    e = [rms([pp[c] for pp in per]) for c in range(len(CS))]
    od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
    rt = "" if base is None else "｜全体 Pπ + 案 A に対する誤差の比（1/4・1/16）%.2f・%.2f" % (e[0] / base[0], e[2] / base[2])
    print("    %-18s｜誤差 %s｜次数（1/4→1/16）%s｜小区間の数 %s%s" % (
        label, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, "・".join("%.2f" % c for c in cn), rt), flush=True)
    return e


def measure_loca():
    """測るだけ（177.9 節。読み方 (ユ)）：密度比 1e3・帯の幅 ±2。(a) 帯の位置 0：擾乱 L・S。(b) 帯の位置 k/7 の 6 つの 2 乗平均：擾乱 L・S・L14。共通の参照（中点則・小区間なし・C = 1/8192）に対する誤差と次数。"""
    res = many([(1e3, 0.0, ("L", "S"))] + [(1e3, a, ("L", "S", "L14")) for a in APOS])
    for label, poss, ics in (("(a) 帯の位置 0", (0.0,), ("L", "S")), ("(b) 帯の位置 k/7 の 6 つの 2 乗平均", APOS, ("L", "S", "L14"))):
        for ic in ics:
            dr = rms([res[(1e3, a)][(ic, "dref")] for a in poss])
            print("%s・擾乱 %s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (label, ic, dr, 3.0 * dr))
            base = None
            for nm, _f in FORMS:
                cn = [float(np.mean([res[(1e3, a)][("数", nm)][c] for a in poss])) for c in range(len(CS))]
                e = _row(nm, dr, [res[(1e3, a)][(ic, nm)] for a in poss], cn, base)
                if base is None:
                    base = e


if __name__ == "__main__":
    entry12(tools, main, {"loca": measure_loca}, PRED, TOOLS, __file__)
