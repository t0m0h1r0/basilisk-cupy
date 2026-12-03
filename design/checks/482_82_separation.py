"""#482 順 82：時間 2 次に要る補正と、交換を破る補正を分ける条件 ―― 「運動量の輸送が、勾配を渦なしのままに保つ」事の、面ごとの必要十分条件。門つき（`_template.entry5`）。
**試作のコードは、読む・呼ぶだけ（`482_74_p1c_specific_term.Mode` を通して `Grid3`・`Transport3Box`）。新しい方式の候補は出さない。未監修。**
読んだコード：39.0 節の表と同じ（`ka.py` の `carry` 102〜116 行・`cv_masks` 52〜64 行・`uniform_cells` 31〜49 行、`grid3.py` の `_sweep0` 216〜246 行）。この台本は、新しい関数を読んでいない。

式（本文は #518 の 45 節）
  `P₂ v = 0 ⇔ M₂ v ∈ range(VG)`。周期の格子では `range(G) = {w：離散の回転 0、成分ごとの平均 0}`。したがって
    **`P₂ T M₀⁻¹VGq = 0 ⇔ curl_h(𝒫 VGq) = 0`（と平均 0）**、`𝒫 = M₂ T M₀⁻¹`（運動量の上の輸送）。
  x の掃引：`p′_u = p_u − d_x 𝔣^u`、`p′_v = p_v − d_x 𝔣^v`（𝔣^u：セルの中心の流束、𝔣^v：x の面の流束）。`curl p′ = curl p − d_x(d_x𝔣^v − d_y𝔣^u)`。
    勾配の運動量（curl p = 0）が渦なしのままである必要十分条件は、**全ての節で `d_x𝔣^v = d_y𝔣^u`**（2 つの族の流束が、1 つのセルの場の勾配になっている）。
  面の値が `c = q_G + χ δ`（δ は一定の係数）の時、これは「χ が、節を囲む面で同じ値（2 つの族の間でも）」と同じ：χ が替わる節にだけ、回転が残る。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 回転の物差し：乱数のセルの場 q で `curl_h(VGq)` ≤ 1e-12（相対）。乱数の速度の場では 0.1 以上。
    (T2) 答えの分かっている行：提供側・k = 0・密度比 1e3・1e6：`curl_h(M₂ T M₀⁻¹VGq)` ≤ 1e-9（相対、全ての節）（補題 78-1）。
    (S1 感度) K-A・k = 0・密度比 1e3：同じ量の最大が 1e-6 以上（相対）。
  `--read`：見込みは PRED。

実行の記録（コミット d20d1a9。`--tools`・`--read`・`--ack` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 勾配 2.1e-15、乱数の場 1.46 ｜ (T2) 提供側・k = 0：1.2e-15 ｜ (S1 感度) K-A・k = 0：1.55e-02
  `--read`（見込み 2 本とも当たり）：回転の残る節の列は、密度比 1e3・1e6、種 1・2・3 の 6 本とも [6, 7, 10, 11, 22, 23, 26, 27]
    回転の最大 ÷ ‖VGq‖ の最大：種 1・2・3 で 1.5298e-02・1.4215e-02・1.2977e-02（密度比 1e3 と 1e6 で同じ値）
    列ごとの値（種 1）：1.53e-02・1.53e-02・2.48e-03・2.48e-03・1.14e-02・1.14e-02・5.87e-03・5.87e-03
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry5  # noqa: E402


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


M74 = _load("m74_for82", "482_74_p1c_specific_term.py")
Mode = M74.Mode

TOOLS = {
    "T1": {"長さ": "該当しない：1 つの場の回転（時間発展なし）"},
    "T2": {"長さ": "該当しない：1 ステップの輸送の後の回転"},
    "S1 感度": {"長さ": "該当しない：1 ステップの輸送の後の回転"},
}

PRED = {
    "E1 K-A の輸送の後の回転は、面の値の式が替わる節にだけ残る": {
        "線": "N = 64、m = 4、K-A、k = 0、密度比 1e3・1e6、台が全体の乱数のセルの場 q（3 本ずつ）：`curl_h(M₂ T M₀⁻¹VGq)` の、節の列ごとの最大（y について）が、"
              "全体の最大の 1e-9 倍を超える列は、[5, 12] ∪ [21, 28] の中だけ。その中に、超える列が 2 つ以上在る",
        "見積もり": "一様でないセルは列 7・8・23・24。内部でない双対の面：u の族はセル 6〜10・22〜26、v の族は x の面 7〜10・23〜26。χ が替わる面と、2 つの族で χ が違う面を囲む節は、列 5〜12・21〜28 の中",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップ（k = 0 は、縁が面の上に在るステップ）",
        "退化": "全体の最大が 0（回転がどこにも無い）なら外れ（K-A でも交換する事になり、見立てが違う）",
    },
    "E2 残る回転の大きさは、密度比に依らない": {
        "線": "同じ q（同じ乱数の種）で、回転の最大 ÷ `‖VGq‖` の最大が、密度比 1e3 と 1e6 で、互いに 5 % 以内",
        "見積もり": "補正の流束は、軽い側の運動量の上の一定の係数（39.1 節 (iii)）。順 78 の Q3・順 79 の C2 と同じ",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "どちらかが 0 なら外れ",
    },
}


def curl_cols(md, k, q, k_out):
    """`curl_h(M_out T_k M_k⁻¹ V G q)` の、節の列ごとの最大（絶対値）と、`V G q` の最大。k_out = k + 1（k = 3 なら、ずらした f₀）。"""
    D, G = md.DG()
    p0 = md.g.V * (G @ q)
    u = p0 / md.mass(k)
    P0, P2, Ak, Tk, Gk = md.parts[k]
    w2 = md.mass(k_out) if k_out < md.ncyc else md.Sb.T @ md.mass(0)
    pu, pv = md.fields(w2 * (Tk @ u))
    curl = (pv - np.roll(pv, 1, 0)) - (pu - np.roll(pu, 1, 1))       # 節 (i, j)：x = i h、y = j h
    return np.abs(curl).max(axis=1), float(np.abs(p0).max())


def curl_plain(md, z):
    pu, pv = md.fields(z)
    curl = (pv - np.roll(pv, 1, 0)) - (pu - np.roll(pu, 1, 1))
    return float(np.abs(curl).max())


def tools():
    ok = {}
    md = Mode(64, 1e3, 4, "donor").build()
    rng = np.random.default_rng(4)
    q = rng.standard_normal(2 * md.n)
    D, G = md.DG()
    t1a = curl_plain(md, G @ q) / float(np.abs(G @ q).max())
    z = rng.standard_normal(md.nz)
    t1b = curl_plain(md, z) / float(np.abs(z).max())
    ok["T1"] = t1a <= 1e-12 and t1b >= 0.1
    print("(T1) 回転の物差し：勾配 %.1e、乱数の場 %.2f  %s" % (t1a, t1b, "当たり" if ok["T1"] else "外れ"))
    w2 = 0.0
    for ratio in (1e3, 1e6):
        mdn = md if ratio == 1e3 else Mode(64, ratio, 4, "donor").build()
        cols, sc = curl_cols(mdn, 0, q, 1)
        w2 = max(w2, float(cols.max()) / sc)
    ok["T2"] = w2 <= 1e-9
    print("(T2) 提供側・k = 0：輸送の後の回転の最大（相対）%.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    mk = Mode(64, 1e3, 4, "KA").build()
    cols, sc = curl_cols(mk, 0, q, 1)
    s1 = float(cols.max()) / sc
    ok["S1 感度"] = s1 >= 1e-6
    print("(S1 感度) K-A・k = 0：輸送の後の回転の最大（相対）%.2e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    allowed = set(range(5, 13)) | set(range(21, 29))
    res = {}
    e1 = True
    for ratio in (1e3, 1e6):
        mk = Mode(64, ratio, 4, "KA").build()
        vals = []
        for seed in (1, 2, 3):
            q = np.random.default_rng(seed).standard_normal(2 * mk.n)
            cols, sc = curl_cols(mk, 0, q, 1)
            mx = float(cols.max())
            over = sorted(int(i) for i in np.where(cols > 1e-9 * mx)[0]) if mx > 0 else []
            e1 &= mx > 0 and set(over) <= allowed and len(over) >= 2
            vals.append(mx / sc)
            print("    密度比 %g・種 %d：回転の最大 ÷ ‖VGq‖ の最大 %.4e ｜ 回転の残る節の列 %s ｜ 列ごとの値（残る列）%s"
                  % (ratio, seed, vals[-1], over, "・".join("%.2e" % (cols[i] / sc) for i in over)), flush=True)
        res[ratio] = vals
    e2 = all(a > 0 and b > 0 and abs(a / b - 1.0) <= 0.05 for a, b in zip(res[1e3], res[1e6]))
    out = {"E1 K-A の輸送の後の回転は、面の値の式が替わる節にだけ残る": e1, "E2 残る回転の大きさは、密度比に依らない": e2}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


if __name__ == "__main__":
    entry5(tools, main, {}, PRED, TOOLS, __file__)
