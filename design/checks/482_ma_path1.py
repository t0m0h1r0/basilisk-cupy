"""#145 の F 7367509229・7367523959（MA の過渡の増幅の確かめ）の、流す前の見込みの材料 ―― 経路 (i)（`S1V3`・`Transport3`・`TransportMA`）で、36 節の線形の 1 ステップ `L_k` を組む。
門つき（`_template.entry5`）。**試作のコードは、読む・呼ぶだけ。新しい節・新しい方式の候補は無い。未監修。**

読んだコード（条件の分岐を 1 行ずつ）
  `prototypes/mac_v3/s1v3.py` の `step` 32〜56 行（経路 (i) の 1 ステップ。P1c の枝は 43〜44 行で `p1b.transport_step`：36.0 節の表と同じ式）。
  `prototypes/mac_v2/transport.py` の `Transport.step` 68 行〜（75〜77 行：K-A の集合は fⁿ から。運ぶ値は `_carried` の口）、`prototypes/mac_v3/transport3.py` の `Transport3`（PLIC の流束）。
  `prototypes/mac_v3/ma.py`：`TransportMA` 84〜113 行（93〜102 行：重みは、ステップの中の `m_w` 個の体積率の集合から。体積率は提供側の輸送で `dt/m_w` ずつ進める。
    104〜107 行：輸送そのものは 1 回。分岐：`centre`・`cform`・`m_w` は既定〔真・"C0"・16〕）、`carry_ma` 71〜81 行（半分の掃引で `q~` を作り、`c = q~_G + w(2a~ + b~)/6`：運ばれる場について線形）。
    `merged_transport` 116〜135 行（`S1V3` の輸送を `TransportMA` に替える）。**予測の段の率（`advect3.advect_rate_T`）は MA で替わらない**（頭の注 6 行）。
  式：非粘性・力なしなら、どの輸送でも `uⁿ⁺¹ = P₂T(uⁿ − g)`（36.1 節）。`T` を経路 (i) の輸送（K-A か MA）に、`A` を `advect_rate_T` の差分に替える。**前提：駆動が粘性 0 で組まれる事（Y7）。粘性が在れば、この式は当たらない。**

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 経路 (i)・K-A・P1c：式の `L₀δu`・`L₁δu` と、`S1V3(carry="KA", form="P1c")` の 1 ステップを呼んだ差分の応答（N = 32、密度比 1e3、擾乱 L・S）の差 ≤ 1e-3（相対、質量のノルム）。
    (T2) 経路 (i)・MA（`m_w` = 16）・P1c：同じ照合を `merged_transport(16)` の中の `S1V3` で。差 ≤ 1e-3。**外れたら、MA には式が当たらない：見込みを置けない。**
    (S1 感度) (T2) の実際の応答に、K-A の式を当てると、差が 1e-3 以上（擾乱 L、k = 0 か 1 のどちらかで）：照合が、MA と K-A を見分ける。
  `--read`：見込みは PRED（経路 (i) と経路 (ii) の線形の列が、K-A で同じである事）。
  `--measure table`：10 本の線形の列（`r(1)`・最初の周期の最大・1024 ステップの最大・周期ごとの固有値・最初のステップの `max|δU^h|`）。

実行の記録（コミット b72a960。`--tools`・`--read`・`--ack`・`--measure table` を、それぞれ別の命令で。見込みの表は #482 の D 7367691323）
  `--tools`（1 回で全て当たり）：(T1) 5.48e-05 ｜ (T2) 7.66e-06 ｜ (S1 感度) MA の応答に K-A の式：9.30e-01・1.49e-02
  `--read`（見込み 1 本、当たり）：X1 経路 (i) の r(1)：密度比 1e3 で 1.7324e-01（差 2.11e-05）、1e4 で 1.7202e+01（差 1.41e-05）
  `--measure table`（測るだけ。N = 64、m = 4。r(1) ｜ r_max〔1024 まで〕｜ 周期ごとの固有値 ｜ 1 ステップのノルムの最大 ｜ 最初のステップの max|δU^h|）
    MA・P1c・1e3・L：2.2138e+01 ｜ 6.8866e+175（1021）｜ 2.198654 ｜ 6.1926 ｜ 2.30e-04。S：9.8922e-01 ｜ 4.9664e+170 ｜ 同 ｜ 同 ｜ 3.40e-05
    MA・P1c・3e3・L：1.7661e+02 ｜ 4.7467e+307（717）｜ 7.131119 ｜ 18.3693 ｜ 6.95e-04。S：9.8995e-01 ｜ 2.9103e+307（729）｜ 同 ｜ 同 ｜ 1.02e-04
    MA・P1c・1e4・L：1.8785e+03 ｜ 1.7464e+308（441）｜ 24.444834 ｜ 61.0999 ｜ 2.32e-03。S：9.9250e-01 ｜ 1.4064e+308（449）｜ 同 ｜ 同 ｜ 3.41e-04
    KA・P1c・L：1e3：1.7324e-01 ｜ 1.0000 ｜ 1.000000 ｜ 1.0755。3e3：1.4436 ｜ 3.9907e+03（1021）｜ 1.022026 ｜ 1.8880。1e4：1.7202e+01 ｜ 7.7673e+28（1021）｜ 1.139644 ｜ 5.8705
    KA・素の形・1e3・L：7.6301e-02 ｜ 1.0000 ｜ 1.000000 ｜ 1.0000
  `--measure nine`（コミット c58db17。測るだけ。#482 の B の順 90 の表〔D 7368218173〕の列 (i)。r(1) L ｜ S ｜ 周期ごとの固有値 ｜ 1 ステップのノルムの最大。密度比 1e3・3e3・1e4 の順）
    提供側・素の形 = 提供側・P1c：L 6.7796e-02・6.6344e-02・6.5834e-02 ｜ S 9.7323e-01・9.7324e-01・9.7325e-01 ｜ 1.000000 ｜ 1.0000
    K-A・素の形：L 7.6301e-02・7.4841e-02・7.4328e-02 ｜ S 9.9312e-01 ｜ 1.000000 ｜ 1.0000
    K-A・P1c：L 1.7324e-01・1.4436e+00・1.7202e+01 ｜ S 9.9309e-01・9.9310e-01・9.9312e-01 ｜ 1.000000・1.022026・1.139644 ｜ 1.0755・1.8880・5.8705
    MA・素の形：L 1.8997e-01・1.8820e-01・1.8758e-01 ｜ S 9.8917e-01・9.8917e-01・9.8918e-01 ｜ 1.000000 ｜ 1.0000
    MA・P1c：L 2.2138e+01・1.7661e+02・1.8785e+03 ｜ S 9.8922e-01・9.8995e-01・9.9250e-01 ｜ 2.198654・7.131119・24.444834 ｜ 6.1926・18.3693・61.0999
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


M74 = _load("m74_for_ma", "482_74_p1c_specific_term.py")

TOOLS = {
    "T1": {"長さ": "1 ステップ：1 ステップの写像の照合（届くまでの長さは無い）。差分の刻み 1e-5 は、36 節の T4 と同じ"},
    "T2": {"長さ": "1 ステップ。MA の重みは、ステップの中の 16 個の体積率から（`m_w` = 16：(a-2) と同じ）"},
    "S1 感度": {"長さ": "1 ステップ（k = 0 と 1 の 2 つを見る：k = 0 は全てのセルが純セルで、MA と K-A の差が小さい事がありうる）"},
}

PRED = {
    "X1 経路 (i) の K-A・P1c の線形の列は、経路 (ii) と同じ": {
        "線": "N = 64、m = 4、K-A、P1c、擾乱 L：経路 (i) の `r(1)` が、経路 (ii) の値（密度比 1e3 で 1.7324e-01、1e4 で 1.7202e+01：37.1 節）と 1 % 以内",
        "見積もり": "`grid3.py` の頭の注「V-2（prototypes.mac_v2）と同じ離散」。両方の軸が周期なら、同じ式のはず",
        "感度": "S1 感度",
        "時刻": "該当しない：最初の 1 ステップ（k = 0：縁が面の上）",
        "退化": "経路 (ii) の値は 0 でない（比は定まる）。経路 (i) の値が有限でなければ外れ",
    },
}


class ModeI(M74.Mode):
    """`Mode` を、経路 (i)（`TwoPhaseGridV3`・`Transport3` か `TransportMA`・`advect_rate_T`）で組んだ物。kind："KA" か "MA"。"""

    def __init__(self, n, ratio, m, kind="KA", C=0.25):
        from prototypes.mac_v3.transport3 import Transport3
        from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
        self.n, self.m, self.ratio, self.carry, self.kind = n, m, ratio, "KA", kind
        self.rate_carry = "donor" if kind == "donor" else "KA"       # 〔12-03、B の順 87 の表の為に足した〕提供側の輸送の時は、率も提供側の値
        self.g = TwoPhaseGridV3(n, "periodic", rho=(1.0, 1.0 / ratio), mu=(0.0, 0.0), shear="area")
        if kind == "MA":
            from prototypes.mac_v3.ma import TransportMA
            self.T = TransportMA(self.g, m_w=16)
        elif kind == "donor":
            self.T = Transport3(self.g, carry="donor")
        else:
            self.T = Transport3(self.g, carry="KA")
        self.C, self.ncyc = C, int(round(1.0 / C))
        self.dt = C / n
        th = 2 * math.pi * m * np.arange(n) / n
        self.c, self.s = np.cos(th), np.sin(th)
        f = np.zeros((n, n))
        f[n // 8: 3 * n // 8, :] = 1.0
        self.f = [f]
        one, zero = np.ones((n, n)), np.zeros((n, n))
        for _ in range(self.ncyc):
            f1, _, _ = self.T.step(self.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), self.dt)
            self.f.append(np.asarray(f1, float))
        self.nz = 4 * n
        self._D = self._G = None

    def A(self, k, eps=1e-6):
        from prototypes.mac_v3.advect3 import advect_rate_T
        n = self.n
        one, zero = np.ones((n, n)), np.zeros((n, n))
        out = np.zeros((4 * n, 4 * n))
        for j in range(4 * n):
            e = np.zeros(4 * n)
            e[j] = 1.0
            du, dv = self.fields(e)
            ap = advect_rate_T(self.g, self.f[k], one + eps * du, zero + eps * dv, carry=self.rate_carry)
            am = advect_rate_T(self.g, self.f[k], one - eps * du, zero - eps * dv, carry=self.rate_carry)
            out[:, j] = self.coords((ap[0] - am[0]) / (2 * eps), (ap[1] - am[1]) / (2 * eps))
        return out


def actual(md, form, k, du, dv, eps=1e-5, tol=1e-12):
    """経路 (i) の `S1V3.step` を実際に呼んだ、一様な流れのまわりの中心差分の応答。"""
    import contextlib
    from prototypes.mac_v3.s1v3 import S1V3
    n = md.n
    one, zero = np.ones((n, n)), np.zeros((n, n))
    out = []
    if md.kind == "MA":
        from prototypes.mac_v3.ma import merged_transport
        ctx = merged_transport(m_w=16)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        for sg in (1.0, -1.0):
            I = S1V3(md.g, carry="KA", form=form, tol=tol, uref=1.0)
            _, U2, V2 = I.step(md.f[k].copy(), one + sg * eps * du, zero + sg * eps * dv, 0.0, md.dt)
            out.append((U2, V2))
    return md.coords((out[0][0] - out[1][0]) / (2 * eps), (out[0][1] - out[1][1]) / (2 * eps))


def compare(md, other=None):
    """式（md の L_k。other を渡すと other の L_k）と、md の実際の応答の差の最大（L・S、k = 0・1）と、(L, k) ごとの値。"""
    src = other or md
    worst, per = 0.0, {}
    for ic in ("L", "S"):
        du, dv = md.y7_init(ic, eps=1.0)
        z0 = md.coords(du, dv)
        for k in (0, 1):
            d = M74.rel_m(md, k + 1, src.Lc[k] @ z0, actual(md, "P1c", k, du, dv))
            per[(ic, k)] = d
            worst = max(worst, d)
    return worst, per


def tools():
    ok = {}
    mk = ModeI(32, 1e3, 2, "KA").build()
    t1, _ = compare(mk)
    ok["T1"] = t1 <= 1e-3
    print("(T1) 経路 (i)・K-A・P1c：式と、S1V3 の 1 ステップの差の最大 %.2e  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    mm = ModeI(32, 1e3, 2, "MA").build()
    t2, _ = compare(mm)
    ok["T2"] = t2 <= 1e-3
    print("(T2) 経路 (i)・MA・P1c：式と、S1V3（merged_transport）の 1 ステップの差の最大 %.2e  %s" % (t2, "当たり" if ok["T2"] else "外れ"))
    _, per = compare(mm, other=mk)
    s1 = max(per[("L", 0)], per[("L", 1)])
    ok["S1 感度"] = s1 >= 1e-3
    print("(S1 感度) MA の実際の応答に、K-A の式を当てた差（L、k = 0・1）%.2e・%.2e  %s" % (per[("L", 0)], per[("L", 1)], "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def row(args):
    kind, form, ratio, ic = args
    md = ModeI(64, ratio, 4, kind).build()
    r = md.march(form, ic, 1024)
    z0 = md.coords(*md.y7_init(ic))
    P0, P2, Ak, Tk, Gk = md.parts[0]
    zU = z0 + 0.5 * md.dt * (P0 @ (Ak @ z0))
    fin = r[np.isfinite(r)]
    return args, float(r[1]), float(r[1:5].max()), float(fin.max()), int(np.argmax(fin)), md.floquet(form), float(max(np.abs(f_).max() for f_ in md.fields(zU))), \
        max(md.wnorm((md.Lc if form == "P1c" else md.Lp)[k], k, k + 1) for k in range(md.ncyc))


def main():
    from multiprocessing import Pool
    with Pool(2) as pool:
        res = pool.map(row, [("KA", "P1c", 1e3, "L"), ("KA", "P1c", 1e4, "L")])
    ref = {1e3: 1.7324e-01, 1e4: 1.7202e+01}
    good = True
    for a, r1, *_ in res:
        dv = abs(r1 / ref[a[2]] - 1.0) if np.isfinite(r1) else float("inf")
        good &= dv <= 0.01
        print("    X1 経路 (i)・K-A・P1c・密度比 %g・L：r(1) = %.4e（経路 (ii) %.4e、差 %.2e）" % (a[2], r1, ref[a[2]], dv), flush=True)
    out = {"X1 経路 (i) の K-A・P1c の線形の列は、経路 (ii) と同じ": good}
    print("(X1)  %s" % ("当たり" if good else "外れ"))
    return out


def main_table():
    """測るだけ：MA の 6 本と、対照の 4 本の線形の列（経路 (i)、N = 64、m = 4、C = 0.25、1024 ステップ）。"""
    from multiprocessing import Pool
    jobs = [("MA", "P1c", r, ic) for r in (1e3, 3e3, 1e4) for ic in ("L", "S")] + [("KA", "P1c", r, "L") for r in (1e3, 3e3, 1e4)] + [("KA", "plain", 1e3, "L")]
    with Pool(10) as pool:
        res = pool.map(row, jobs)
    for a, r1, rc, rm, im, fl, dU, nm in res:
        print("    %s・%s・密度比 %g・%s：r(1) %.4e ｜ 最初の周期の最大 %.4e ｜ r_max（1024 まで）%.4e〔ステップ %d〕｜ 周期ごとの固有値の最大（m = 4）%.6f ｜ 1 ステップのノルムの最大 %.4f ｜ 最初のステップの max|δU^h| %.2e"
              % (a[0], a[1], a[2], a[3], r1, rc, rm, im, fl, nm, dU), flush=True)


def nine_job(args):
    kind, ratio = args
    md = ModeI(64, ratio, 4, kind).build()
    out = {}
    for form in ("plain", "P1c"):
        Ls = md.Lc if form == "P1c" else md.Lp
        out[form] = (float(md.march(form, "L", 1)[1]), float(md.march(form, "S", 1)[1]), md.floquet(form), max(md.wnorm(Ls[k], k, k + 1) for k in range(md.ncyc)))
    return args, out


def main_nine():
    """測るだけ（#482 の B の 7368129823：順 87 の表の列 (i)）：輸送 3 つ（提供側・K-A・MA）× 形 2 つ（素の形・P1c）× 密度比 1e3・3e3・1e4 の、線形の `r(1)`（擾乱 L・S）。
    R2c は、非粘性・力なしでは P1c と同じ式（土台は `u − g`、掛け戻しは無い：15.1 節の定義と 36.1 節 (iii)）なので、P1c の値を写す。"""
    from multiprocessing import Pool
    jobs = [(kind, r) for kind in ("donor", "KA", "MA") for r in (1e3, 3e3, 1e4)]
    with Pool(9) as pool:
        res = pool.map(nine_job, jobs)
    for (kind, r), out in res:
        for form in ("plain", "P1c"):
            rl, rs, fl, nm = out[form]
            print("    輸送 %s・形 %s・密度比 %g：r(1) L %.4e ｜ S %.4e ｜ 周期ごとの固有値（m = 4）%.6f ｜ 1 ステップのノルムの最大 %.4f" % (kind, form, r, rl, rs, fl, nm), flush=True)


if __name__ == "__main__":
    entry5(tools, main, {"table": main_table, "nine": main_nine}, PRED, TOOLS, __file__)
