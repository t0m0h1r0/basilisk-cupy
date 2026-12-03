"""#482 自選 順 87：線形の列の増幅が持続しない理由の候補 2 つ（46.2 節）の確かめ。門つき（`_template.entry5`）。
 (a) 縁が ε だけ先に（縁の先の列に f = ε）・後に（縁の列が f = 1 − ε）面に届いた基の状態での、周期ごとの固有値。K-A の集合の判定（`ka.py` の `uniform_cells`：相対 1e-12）が、同期した状態と替わる。
 (b) 線形の列（同期した基の状態）の中で `max|δU^h|` が 0.3・1・3 に届くステップと、記録（#536：`docs/figures/e4i_boundary.json`）の `r_max` のステップ（17・57・9・9）の照合。
**試作のコードは、読む・呼ぶだけ（`482_74_p1c_specific_term.Mode`）。新しい方式の候補は出さない。未監修。**
読んだコード（分岐）：`prototypes/mac_v3/ka.py` の `uniform_cells` 31〜49 行（40 行：`|ρ_近傍 − ρ| ≤ 1e-12 |ρ|`。f = ε のセルは、密度が相対 `ε r` だけ違い、ε r > 1e-12 で「一様でない」）、`cv_masks` 52〜64 行。ほかは 39.0・42.0 節の表。
式：一様な並進では、縁の位置が ε だけずれた配置も、1/C ステップで 1 セル進む周期の配置（道具の行 T2 で確かめる）。その基の状態のまわりで、36 節の `L_k` と周期の写像を組む。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：ε = 0 で、密度比 1e4・m = 4 の周期ごとの固有値が 1.139644（±1e-5：37.1 節の表）。
    (T2) ずれた基の状態が周期である事：ε = 1e-8（先・後の 2 通り、密度比 1e4）で、`f` を 4 ステップ進めた物が、`f₀` を 1 セルずらした物と 1e-12 で同じ。
    (S1 感度) 集合が実際に替わる事：内部の u の制御体積の数が、ε = 0 と ε = 1e-8（先・後）で違う（どちらも 1 列分 = N 個以上、減る）。
  `--read`：見込み（(a) は先読み、(b) は記録との照合）は PRED。

実行の記録（コミット 469b0f5。`--tools`・`--read`・`--ack` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 1.139644 ｜ (T2) 6.1e-17 ｜ (S1 感度) 3712 → 3648・3648
  `--read`（見込み 2 本：M1 当たり、**M2 外れ**）
    密度比 5e3：同期 1.062656（ノルム 2.985）｜ 先・ε = 1e-10・1e-8・1e-6：1.004761・1.004730・1.002137（ノルム 2.148・2.148・2.160）｜ 後：全て 1.000000（ノルム 1.000）
    密度比 1e4：同期 1.139644（5.870）｜ 先：1.020282・1.020120・1.007855（4.111・4.112・4.210）｜ 後：全て 1.000000（1.000）
    密度比 1e5：同期 7.186266（58.783）｜ 先：1.786380・2.186605・20.053613（40.747・40.832・72.231）｜ 後：全て 1.000000（1.000）
    max|δU^h| が 0.3・1・3 に届くステップ：密度比 1e4・L 229・265・301（記録 17 ×）、1e4・S 225・261・293（57 ×）、1e5・L 9・9・13（9 ○）、1e5・S 13・13・17（9 ×）
  `--measure eps`（コミット c9566ec。測るだけ。密度比 1e5。内部の u の制御体積の数｜模型の周期ごとの固有値の最大｜1 周期の写像のノルム｜冪のノルムの最大〔n ≤ 8〕）
    先・ε = 0・1e-18・5e-18：3712｜7.186266｜32.0575｜2.7212e+07。2e-17・1e-16・1e-14：3648｜1.781378｜23.0024｜2.5376e+03。3e-13：1.781393｜23.0025｜2.5377e+03。9e-13：1.781423｜2.5379e+03。
      1.1e-12：1.781433｜2.5380e+03。3e-12：1.781528｜2.5386e+03。1e-10：1.786380｜23.0033｜2.5718e+03。1e-8：2.186605｜23.0903｜7.7809e+03。1e-6：20.053613｜44.2417｜5.9688e+10
    後・ε = 0・1e-18・5e-18・2e-17：3712｜7.186266｜32.0575｜2.7212e+07。1e-16・1e-14・3e-13・9e-13：3712｜1.000000｜1.0000｜1.0000。1.1e-12 から 1e-6：3648｜1.000000｜1.0000｜1.0000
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


M74 = _load("m74_for87", "482_74_p1c_specific_term.py")
Mode = M74.Mode
REC = {(1e4, "L"): 17, (1e4, "S"): 57, (1e5, "L"): 9, (1e5, "S"): 9}

TOOLS = {
    "T1": {"長さ": "該当しない：周期の積の固有値"},
    "T2": {"長さ": "4 ステップ（1 周期）：帯が 1 セル進む長さ"},
    "S1 感度": {"長さ": "該当しない：始めの配置の集合"},
}

PRED = {
    "M1 縁が ε だけずれた基の状態では、周期ごとの固有値の 1 からの超過が、同期した時の 2 割以下": {
        "線": "N = 64、m = 4、K-A、P1c、密度比 1e4・1e5、ε = 1e-8、ずれ 2 通り（先：縁の先の列に f = ε。後：縁の列が f = 1 − ε）の 4 つ：`ρ_ε − 1 ≤ 0.2 (ρ_0 − 1)`（ρ：周期ごとの固有値の最大）",
        "見積もり": "見立て：集合が替わると、帯の面と内部の面の切り替えが 1 セル先へ動き、`g` の大きい所から離れる。42.2 節：ε = 1e-9 で 1 ステップのノルムが 588 → 409（下がり方は 3 割で、2 割以下まで下がる根拠は弱い：外れうる）",
        "感度": "S1 感度",
        "時刻": "該当しない：周期の写像（ε = 0 は、縁が面の上に在る配置。ε > 0 は、面からずれた配置）",
        "退化": "`ρ_0 − 1 ≤ 0` なら外れ（比べる物が無い）",
    },
    "M2 記録の `r_max` のステップは、線形の列の `max|δU^h|` が 0.3 に届くステップと、3 に届くステップ + 4 の間（照合）": {
        "線": "N = 64、m = 4、K-A、P1c、密度比 1e4・1e5 × 擾乱 L・S：`n(max|δU^h| ≥ 0.3) ≤ n_記録 ≤ n(max|δU^h| ≥ 3) + 4`（`n_記録` = 17・57・9・9）。4 本とも",
        "見積もり": "42.2 節：1 ステップは `max|δU^h|` = 0.5 まではほぼ線形（差 0.4 %）、3 で差 14 %（運ぶ速度の符号が替わる面が出る）。46.2 節の目安：記録の速さの最大 × `(τ/2)‖A₀‖` は 0.49・10・42",
        "感度": "S1 感度",
        "時刻": "記録の `r_max` のステップ（面の上の時刻とは限らない）。線形の列は毎ステップ",
        "退化": "0.3 に、1024 ステップの中で届かない本は外れ。3 に届かない本は、上の端を 1024 と読む",
    },
}


def base(n, ratio, m, eps, kind):
    """縁が eps だけずれた基の状態の `Mode`（kind："sync"・"over"・"lag"）。f の列を作り直す。"""
    md = Mode(n, ratio, m, "KA")
    if kind != "sync" and eps > 0:
        f0 = md.f[0].copy()
        if kind == "over":
            f0[3 * n // 8, :] = eps
        else:
            f0[3 * n // 8 - 1, :] = 1.0 - eps
        one, zero = np.ones((n, n)), np.zeros((n, n))
        md.f = [f0]
        for _ in range(md.ncyc):
            f1, _, _ = md.T.step(md.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), md.dt)
            md.f.append(np.asarray(f1, float))
    return md


def floq(args):
    n, ratio, m, eps, kind = args
    md = base(n, ratio, m, eps, kind).build()
    return args, md.floquet("P1c"), max(md.wnorm(md.Lc[k], k, k + 1) for k in range(md.ncyc))


def n_interior(md):
    from prototypes.mac_v3.ka import cv_masks, uniform_cells
    mu, mv = cv_masks(uniform_cells(md.f[0], md.g.rho1, md.g.rho2, True, True), True, True)
    return int(mu.sum())


def track_dU(ratio, ic, steps=1024, n=64, m=4):
    md = Mode(n, ratio, m, "KA").build()
    z = md.coords(*md.y7_init(ic))
    nc = md.ncyc
    out = [0.0]
    for s_ in range(steps):
        k = s_ % nc
        P0, P2, Ak, Tk, Gk = md.parts[k]
        zU = z + 0.5 * md.dt * (P0 @ (Ak @ z))
        out.append(float(max(np.abs(f_).max() for f_ in md.fields(zU))))
        z = md.Lc[k] @ z
        if k == nc - 1:
            z = md.Sb @ z
        if not np.isfinite(out[-1]) or out[-1] > 1e100:
            break
    return np.array(out)


def first(v, level):
    idx = np.where(v >= level)[0]
    return int(idx[0]) if idx.size else None


def tools():
    ok = {}
    _, r0, _ = floq((64, 1e4, 4, 0.0, "sync"))
    ok["T1"] = abs(r0 - 1.139644) <= 1e-5
    print("(T1) ε = 0・密度比 1e4：周期ごとの固有値 %.6f  %s" % (r0, "当たり" if ok["T1"] else "外れ"))
    w2, cnt = 0.0, []
    m0 = base(64, 1e4, 4, 0.0, "sync")
    c0 = n_interior(m0)
    for kind in ("over", "lag"):
        md = base(64, 1e4, 4, 1e-8, kind)
        w2 = max(w2, float(np.abs(md.f[md.ncyc] - np.roll(md.f[0], 1, 0)).max()))
        cnt.append(n_interior(md))
    ok["T2"] = w2 <= 1e-12
    print("(T2) ずれた基の状態（ε = 1e-8、先・後）：4 ステップ後と、1 セルずらした f₀ の差 %.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    ok["S1 感度"] = all(c0 - c >= 64 for c in cnt)
    print("(S1 感度) 内部の u の制御体積の数：ε = 0 で %d、ε = 1e-8 の先・後で %d・%d  %s" % (c0, cnt[0], cnt[1], "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    from multiprocessing import Pool
    jobs = [(64, r, 4, 0.0, "sync") for r in (5e3, 1e4, 1e5)]
    jobs += [(64, r, 4, e, kind) for r in (5e3, 1e4, 1e5) for e in (1e-10, 1e-8, 1e-6) for kind in ("over", "lag")]
    with Pool(11) as pool:
        res = dict((a, (fl, nm)) for a, fl, nm in pool.map(floq, jobs))
    m1 = True
    for r in (5e3, 1e4, 1e5):
        f0 = res[(64, r, 4, 0.0, "sync")][0]
        row = []
        for e in (1e-10, 1e-8, 1e-6):
            for kind in ("over", "lag"):
                fl, nm = res[(64, r, 4, e, kind)]
                row.append("%s・ε = %g：%.6f（ノルム %.3f）" % ("先" if kind == "over" else "後", e, fl, nm))
                if r in (1e4, 1e5) and e == 1e-8:
                    m1 &= (f0 - 1.0 > 0) and (fl - 1.0 <= 0.2 * (f0 - 1.0))
        print("    密度比 %g：同期 %.6f（ノルム %.3f）｜ %s" % (r, f0, res[(64, r, 4, 0.0, "sync")][1], " ｜ ".join(row)), flush=True)
    m2 = True
    for (ratio, ic), rec in REC.items():
        v = track_dU(ratio, ic)
        n03, n1, n3 = first(v, 0.3), first(v, 1.0), first(v, 3.0)
        hit = n03 is not None and n03 <= rec <= (n3 if n3 is not None else 1024) + 4
        m2 &= hit
        print("    密度比 %g・%s：max|δU^h| が 0.3・1・3 に届くステップ %s・%s・%s ｜ 1・5・9 ステップ目の値 %.2e・%.2e・%.2e ｜ 記録の r_max のステップ %d  %s"
              % (ratio, ic, n03, n1, n3, v[1], v[5], v[9], rec, "○" if hit else "×"), flush=True)
    out = {"M1 縁が ε だけずれた基の状態では、周期ごとの固有値の 1 からの超過が、同期した時の 2 割以下": m1,
           "M2 記録の `r_max` のステップは、線形の列の `max|δU^h|` が 0.3 に届くステップと、3 に届くステップ + 4 の間（照合）": m2}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


def cycle_stats(args):
    """縁を eps だけずらした基の状態の：内部の u の制御体積の数、模型の周期ごとの固有値の最大、1 周期の写像の質量のノルム、その冪のノルムの最大（n ≤ 8）。"""
    n, ratio, m, eps, kind = args
    md = base(n, ratio, m, eps, kind)
    cnt = n_interior(md)
    md.build()
    F = np.eye(md.nz)
    for k in range(md.ncyc):
        F = md.Lc[k] @ F
    F = md.Sb @ F
    w = np.sqrt(md.mass(0))
    B = w[:, None] * F / w[None, :]
    Pw, pn = np.eye(md.nz), []
    for _ in range(8):
        Pw = B @ Pw
        pn.append(float(np.linalg.norm(Pw, 2)))
    return args, cnt, float(np.abs(np.linalg.eigvals(F)).max()), pn[0], max(pn), int(np.argmax(pn)) + 1


def main_eps():
    """測るだけ（#145 の B の その 56 の (iii)：位置への敏感さを、切り替えの不連続と丸めに分ける為の、位置を連続に動かした表）。
    N = 64、m = 4、K-A、P1c、密度比 1e5。集合の判定（`ka.py` 40 行：`|Δρ| ≤ 1e-12 |ρ|`）が替わる所は、先へのずれで ε(r − 1) = 1e-12（ε ≈ 1e-17）、後へのずれで ε = 1e-12 のはず。"""
    from multiprocessing import Pool
    eps_list = (0.0, 1e-18, 5e-18, 2e-17, 1e-16, 1e-14, 3e-13, 9e-13, 1.1e-12, 3e-12, 1e-10, 1e-8, 1e-6)
    jobs = [(64, 1e5, 4, e, kind) for kind in ("over", "lag") for e in eps_list]
    with Pool(13) as pool:
        res = pool.map(cycle_stats, jobs)
    for (n, ratio, m, e, kind), cnt, fl, n1, pm, im in res:
        print("    %s・ε = %-7g：内部の u の制御体積 %d ｜ 模型の周期ごとの固有値の最大 %.6f ｜ 1 周期の写像のノルム %.4f ｜ 冪のノルムの最大（n ≤ 8）%.4e（n = %d）"
              % ("先" if kind == "over" else "後", e, cnt, fl, n1, pm, im), flush=True)


if __name__ == "__main__":
    entry5(tools, main, {"eps": main_eps}, PRED, TOOLS, __file__)
