"""#482 順 83：線形の列の増幅が、実際の本で持続しない理由 ―― 線形の列の中で、縁の位置のずれ ε を追い、`ε r` が 10・100・1000 に届くステップを、記録（#536・#530）の `r_max` のステップと照らす。
門つき（`_template.entry5`）。**試作のコードは、読む・呼ぶだけ（`482_74_p1c_specific_term.Mode`）。新しい方式の候補は出さない。未監修。記録は既に出ている物なので、これは「照合」で、先読みの見込みではない（線は、この台本の計算の前に固定）。**
読んだコード：42.0 節の表と同じ。記録：`docs/figures/e4i_boundary.json`（#536、C・E の OK 済み。鍵 `t_r_max`・`dt`・`r_max`・`r_1_4_8`・`inf_ratio_max`・`r_end`）、#530（#319 の A 7363656764：密度比 1e6・L の `r_max` は t = 1.27）。

式（本文は #518 の 46 節）
  縁の位置のずれ（h の単位、波数 m の成分の振幅）：`ε(n) = |C Σ_{k<n} δU^h_k(縁の面)|`、`δU^h_k = (I + (τ/2)P_kA_k) δu_k`（予測の速度の擾乱。縁の先のセルに入る重い相の体積は、縁の面の体積の流束で決まる：`grid3.py` の `phase_flux` 201 行）。
  42.2 節：1 ステップのノルムは `ε r ≈ 1` で最大、10〜100 を超えると下がり、1e4 で 1.0000。**線形の増幅は、`ε r` が 10〜1000 に届く頃に止まる、と見立てる【(仮)】。**

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) この台本の列の `r(1)`・`r(4)`・`r(8)` が、`Mode.march` の値と 1e-10（相対）で同じ（密度比 1e4・擾乱 L）。
    (S1 感度) 擾乱 L の 8 ステップ目の `ε r` が、密度比 1e4 と 1e5 で 10 倍以上違う（物差しが、密度比に応える）。
  `--read`：見込み（照合）は PRED。

実行の記録（コミット dfcbc63。`--tools`・`--read`・`--ack` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 0.0e+00 ｜ (S1 感度) 8 ステップ目の ε r：密度比 1e4 4.467e-05、1e5 1.239e-02
  `--read`（照合 1 本：**外れ**。4 本とも ×）
    密度比 1e4・L：ε r が 1・10・100・1000 に届くステップ 277・345・417・489 ｜ ε r（1・4・8 ステップ目）2.11e-04・2.11e-04・4.47e-05 ｜ 記録 17
    密度比 1e4・S：281・345・413・481 ｜ 2.43e-03・9.39e-03・1.86e-02 ｜ 記録 57
    密度比 1e5・L：17・21・25・29 ｜ 2.11e-03・2.10e-03・1.24e-02 ｜ 記録 9
    密度比 1e5・S：21・25・29・33 ｜ 2.43e-02・9.39e-02・1.88e-01 ｜ 記録 9
    密度比 1e6・L：5・9・13・13 ｜ 2.11e-02・2.10e-02・1.41e+00。密度比 1e6・S：5・9・13・17 ｜ 2.43e-01・9.39e-01・2.07e+00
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


M74 = _load("m74_for83", "482_74_p1c_specific_term.py")
Mode = M74.Mode

# 記録（`docs/figures/e4i_boundary.json`：`t_r_max ÷ dt`）
REC = {(1e4, "L"): 17, (1e4, "S"): 57, (1e5, "L"): 9, (1e5, "S"): 9}

TOOLS = {
    "T1": {"長さ": "8 ステップ：記録の `r_1_4_8` と同じ長さ（線形の列の再計算なので、届くまでの長さは無い）"},
    "S1 感度": {"長さ": "8 ステップ（2 周期）：`ε` が積もり始める長さ。1 周期目から 0 でない事は、表で見る"},
}

PRED = {
    "R1 記録の `r_max` のステップは、線形の列の `ε r` が 10 に届くステップと、1000 に届くステップ + 4 の間": {
        "線": "N = 64、m = 4、K-A、P1c、密度比 1e4・1e5 × 擾乱 L・S の 4 本：`n(ε r ≥ 10) ≤ n_記録 ≤ n(ε r ≥ 1000) + 4`（`n_記録` = 17・57・9・9）。4 本とも",
        "見積もり": "42.2 節：1 ステップのノルムは `ε r` = 10 で同期の時の 0.4 倍、100 で 0.02〜0.2 倍、1e4 で 1。線形の列の `ε` は、育つ擾乱とともに指数関数で増えるので、10 から 1000 までは数周期",
        "感度": "S1 感度",
        "時刻": "記録の `r_max` のステップ（面の上の時刻とは限らない：17・57・9 は、4 の倍数でない）。線形の列は毎ステップ追う",
        "退化": "`ε r` が、1024 ステップの中で 10 に届かない本は外れ。1000 に届かない本は、上の端を 1024 と読む",
    },
}


def track(ratio, ic, steps=1024, n=64, m=4):
    """線形の列。戻り値：r（毎ステップ）、ε r（毎ステップの後）。"""
    md = Mode(n, ratio, m, "KA").build()
    z = md.coords(*md.y7_init(ic))
    nc = md.ncyc
    ms = [md.mass(k) for k in range(nc)]
    e0 = float((ms[0] * z * z).sum())
    i_f = 3 * n // 8
    acc = np.zeros(2)
    r, er = [1.0], [0.0]
    for s_ in range(steps):
        k = s_ % nc
        P0, P2, Ak, Tk, Gk = md.parts[k]
        zU = z + 0.5 * md.dt * (P0 @ (Ak @ z))
        acc += md.C * np.array([zU[i_f], zU[n + i_f]])
        z = md.Lc[k] @ z
        if k == nc - 1:
            z = md.Sb @ z
        r.append(float((ms[(k + 1) % nc] * z * z).sum()) / e0)
        er.append(float(np.hypot(*acc)) * ratio)
        if not np.isfinite(r[-1]) or r[-1] > 1e200:
            break
    return np.array(r), np.array(er), md


def first(er, level):
    idx = np.where(er >= level)[0]
    return int(idx[0]) if idx.size else None


def tools():
    ok = {}
    r, er, md = track(1e4, "L", steps=8)
    ref = md.march("P1c", "L", 8)
    t1 = float(np.abs(r - ref).max() / np.abs(ref).max())
    ok["T1"] = t1 <= 1e-10
    print("(T1) 列の r（8 ステップ）と Mode.march の差（相対）%.1e  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    r5, er5, _ = track(1e5, "L", steps=8)
    ok["S1 感度"] = er[-1] > 0 and er5[-1] / er[-1] >= 10.0
    print("(S1 感度) 8 ステップ目の ε r：密度比 1e4 %.3e、1e5 %.3e  %s" % (er[-1], er5[-1], "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    good = True
    for ratio in (1e4, 1e5, 1e6):
        for ic in ("L", "S"):
            r, er, md = track(ratio, ic)
            n10, n100, n1000 = first(er, 10.0), first(er, 100.0), first(er, 1000.0)
            n1 = first(er, 1.0)
            rec = REC.get((ratio, ic))
            txt = ""
            if rec is not None:
                hit = n10 is not None and n10 <= rec <= (n1000 if n1000 is not None else 1024) + 4
                good &= hit
                txt = " ｜ 記録の r_max のステップ %d  %s" % (rec, "○" if hit else "×")
            val = lambda k: ("%.3e" % r[k]) if (k is not None and k < r.size) else "―"     # noqa: E731
            print("    密度比 %g・%s：ε r が 1・10・100・1000 に届くステップ %s・%s・%s・%s ｜ そこでの線形の r %s・%s・%s・%s ｜ ε r（1・4・8 ステップ目）%.2e・%.2e・%.2e%s"
                  % (ratio, ic, n1, n10, n100, n1000, val(n1), val(n10), val(n100), val(n1000), er[1], er[4], er[8], txt), flush=True)
    out = {"R1 記録の `r_max` のステップは、線形の列の `ε r` が 10 に届くステップと、1000 に届くステップ + 4 の間": good}
    print("(R1)  %s" % ("当たり" if good else "外れ"))
    return out


if __name__ == "__main__":
    entry5(tools, main, {}, PRED, TOOLS, __file__)
