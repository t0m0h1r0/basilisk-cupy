"""#482 順 129（B 7466417291、#145 の B 7466416969 の「D の順 129」。行：G2。1 項目）：小区間の圧力の解きの費用と、局所で足りるか。#518 の 93 節。門つき（`_template.entry10`）。
**模型まで。新しい方式の採用の提案ではない。凍結した形には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物（`482_125_source.py` の `BandF`）：**CCD ではない**。
模型：90・91 節と同じ、拘束つきの帯の並進（Y7 の型・N = 32・a = 0・提供側の値・波数 4）。縁の近くの擾乱 L。
読む物（B の 3 点）
  (1) 同じ精度での費用：誤差 ＝ 帯が 1 セル進んだ時刻の解 − 参照の解（質量のノルム、÷ 始めのノルム）。参照 ＝ 形 P の、細かい刻み（C = 1/2048）の解。
      費用の数え方（1 セル進む間）：**圧力の解き**＝ 形 P：1 ステップに 2 回（拘束つきの段の解き + 終わりの射影）→ `2/C`。形 Pπ(q)：1 ステップに `2q` 回 → `2q/C`
      （入る値の自己無撞着の解きは数えていない：形 Pπ に有利な数え方）。輸送の段：どちらも `1/C`（形 Pπ は、局所の閉じた解の評価が q 回）。
      **同じ圧力の解きの回数での比べ**：形 Pπ(q)・刻み C と、形 P・刻み C/q（どちらも `2q/C` 回）。
      基準（P1c × K-A：`482_74_p1c_specific_term.py` の `Mode(…, carry="KA").build().Lc`）：1 ステップに圧力の解き 2 回（予測の段の射影 P₀・終わりの射影 P₂）。運ぶ値が違うので、
      時間について連続な極限が形 P とは違う：誤差は、自分の細かい刻み（C = 1/128）の解との差で読む（測るだけの行）。
  (2) 局所で足りるか：形 Pπ の「小区間ごとの圧力と拘束」を、界面の近くの帯 B（縁のセルから ±w 個のセル）だけに限る形 Ploc(q, w)。
      帯の外の圧力は、ステップに 1 つ（力 `f̄ = D_外ᵀ p̄`、ステップの間 一定）。拘束：小区間ごとに `D_B v_j = 0`（帯のセルの発散）、ステップ全体で `D_外 ⟨u⟩ = 0`。
      小区間の終わりの射影は、`Z_B = {D_B u = 0}` へ（質量の内積。帯のセルの圧力だけの小さい系）。ステップの終わりに、全体の射影（`D u₁ = 0`）。
      全体の圧力の解きは、1 ステップに 2 回のまま（ステップに 1 つの p̄ の解き〔帯の小さい系と結ばれている〕 + 終わりの射影）。帯の小さい系は `2q` 回。
      w を「全てのセル」にすると形 Pπ(q)、帯を空にすると形 P に一致する（道具の行 K1・K2）。
      補題 129-1（93.2 節）：形 Ploc(q, w) の 1 ステップは、質量のノルムを増やさない（圧力の仕事：帯の分は小区間ごとに 0〔`v_j ∈ Z_B`、帯の力 `⊥ Z_B`〕、外の分はステップの和で `−p̄ᵀ D_外⟨u⟩ = 0`）。
  (3) 要る小区間の数の、密度比への依り方（1e4・1e5・1e6）：形 Pπ(q)（全体）で、比 2 つ（C = 1/4 → 1/32）が [3.5, 4.5] に入る最小の q（2 の冪）。
道具の行（`--tools`）
  (K1) 帯 ＝ 全てのセル：形 Ploc(4, 全体) の 1 ステップの写像 − 形 Pπ(4)（密度比 100・C = 1/4・全てのステップ）≤ 丸めの線 × q。
  (K2) 帯 ＝ 空：形 Ploc(4, 空) − 形 P ≤ 丸めの線 × q（力と入る値が一定なら、小区間に分けても同じ解）。
  (K3) 形 Ploc(4, w = 1) の作り：`D_外⟨u⟩`・`D u₁` の残り（÷ ‖D‖‖u₀‖）≤ 1e-9、u の線の一様な場の像 − 1 ≤ 丸めの線 × q、u の線の運動量の和の残り ÷ 質量の最大 ≤ 丸めの線 × q（密度比 100・C = 1/4・全てのステップ）。
  (K4) 参照の解：形 P（C = 1/1024）と形 Pπ(4)（C = 1/256）の解の差 ≤ 1e-5（密度比 100。時間について連続な極限が同じである事と、参照の精度）。
  (S1 感度)・(S2 感度)：`482_128` と同じ（陰的 Euler で比 ≤ 3、質量を入れない射影でノルム − 1 ≥ 1e-3）。
  (M0) 最小の組（印字）：**密度比 100（低下の在る升目）**。(1) 形 P（C = 1/4 〜 1/128）・形 Pπ(q = 2・4・8、C = 1/4 〜 1/32）の誤差と、同じ圧力の解きの回数での比。
       (2) 形 Ploc(4, w = 0・1・2・4) の比・誤差・ノルム。
見込み：下の PRED。**段 1（このコミット）は、補題の見込み H0 だけ。密度比 1e3 以上の見込みは、M0（密度比 100）の後に、段 2 で足して固定する。**
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10, rlab  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P128 = _load("p128", "482_128_pressure_in_step.py")
P127, P125 = P128.P127, P128.P125
tol, coef, CP = P127.tol, P127.coef, P127.CP
TY = "帯の並進の模型（拘束つき・提供側・局所の閉じた解。圧力を小区間ごとに解く形と、その帯だけの形）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0",
       "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形・縁の近く（L）"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K2": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K4": {"長さ": "N = 32、密度比 100、C = 1/256・1/1024、1 セル"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 100、C = 1/4〜1/128（印字だけ）"},
}

PRED = {
    "H0（補題 129-1）帯だけで小区間の圧力を解く形 Ploc(q, w) の 1 ステップは、質量のノルムを増やさない": {
        "線": "N = 32・密度比 1e2・1e3・1e6、C = 1/4・1/16、q = 4、w = 0・2、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` の q 倍以下",
        "見積もり": "補題 128-1 と同じ収支。帯の圧力の力は `⊥ Z_B` で、小区間の時間平均 `v_j ∈ Z_B`：仕事 0。外の圧力の力 `f̄ = D_外ᵀ p̄` の仕事の和は `−p̄ᵀ D_外⟨u⟩ = 0`。"
                    "小区間の終わりの `Z_B` への射影・ステップの終わりの `Z` への射影は、質量の内積で直交（93.2 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 形="Ploc(4, w)"),
        "軸": {"密度比": [1e2, 1e6], "w": [0, 2]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
    },
}


# ---------------------------------------------------------------- 式
def band_rows(B, w):
    """帯のセル（縁のセル n/8・3n/8 から ±w 個）の、発散の行の印（cos・sin の 2n 行）。w = None：全てのセル。w < 0：空。"""
    n = B.n
    mk = np.zeros(n, bool)
    if w is None:
        mk[:] = True
    elif w >= 0:
        for e in (n // 8, 3 * n // 8):
            for j in range(-w, w + 1):
                mk[(e + j) % n] = True
    return np.tile(mk, 2)


def p_loc(B, k, q, w, info=None):
    """形 Ploc(q, w) の 1 ステップ：返す T（u₁ = T u₀）。info（dict）を渡すと、`D_外⟨u⟩` の写像などを入れる。"""
    sb = P128.Sub(B, k, q)
    Z, nz = sb.Z, 4 * sb.n
    D = B.D
    rows = band_rows(B, w)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))         # u_j = Uu u₀ + Uc c + Uf f̄
    Au, Ac, Af = np.zeros((nz, nz)), np.zeros((nz, nz)), np.zeros((nz, nz))
    for j in range(q):
        W, _W2, X = coef(sb.m[j], sb.m[j + 1], sb.Fin, sb.F)
        K = (ZB.T / X[None, :]) @ ZB
        Yu = np.linalg.solve(K, ZB.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, ZB.T * ((1.0 - W) / X)[None, :])
        Yf = -np.linalg.solve(K, ZB.T) / q                                # 外の力（小区間に f̄/q）：`X⁻¹(−X f̄/q) = −f̄/q`
        Vu, Vc, Vf = ZB @ Yu @ Uu, ZB @ (Yu @ Uc + Yc), ZB @ (Yu @ Uf + Yf)
        Au, Ac, Af = Au + Vu / q, Ac + Vc / q, Af + Vf / q
        Pj = ZB @ np.linalg.solve((ZB.T * sb.m[j + 1][None, :]) @ ZB, ZB.T)
        Uu, Uc, Uf = (Pj @ (sb.m[j][:, None] * Uu - sb.F[:, None] * Vu),
                      Pj @ (sb.m[j][:, None] * Uc + np.diag(sb.Fin) - sb.F[:, None] * Vc),
                      Pj @ (sb.m[j][:, None] * Uf - sb.F[:, None] * Vf - I / q))
    S = np.linalg.inv(I - Ac @ sb.R)                                       # ⟨u⟩ = S (Au u₀ + Af f̄)
    if Do.shape[0]:
        Mp = Do @ S @ Af @ Do.T
        Pb = -np.linalg.lstsq(Mp, Do @ S @ Au, rcond=1e-12)[0]            # p̄ = Pb u₀（圧力の定数の分は、最小ノルムで）
        Fm = Do.T @ Pb
    else:
        Fm = np.zeros((nz, nz))
    Um = S @ (Au + Af @ Fm)                                                # ⟨u⟩ = Um u₀
    Cm = sb.R @ Um
    uq = Uu + Uc @ Cm + Uf @ Fm
    T = Z @ np.linalg.solve((Z.T * sb.m[q][None, :]) @ Z, (Z.T * sb.m[q][None, :]) @ uq)
    if info is not None:
        info["Do_mean"] = Do @ Um if Do.shape[0] else np.zeros((1, nz))
        info["DB_first"] = DB @ (ZB @ (Yu @ Uu)) if DB.shape[0] else np.zeros((1, nz))
    return T


def umap(B, k, form, q=1, w=None):
    if form == "Ploc":
        return p_loc(B, k, q, w)
    return P128.umap(B, k, form, q)


def gmap(B, k, form, q=1, w=None):
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * umap(B, k, form, q, w) / s0[None, :]


_SOL = {}


def march(ratio, C, form, q=1, w=None, ic="L", n=32, m=4):
    key = (ratio, C, form, q, w, ic)
    if key not in _SOL:
        B = P125.get(n, ratio, m, C)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = gmap(B, k, form, q, w) @ g
        _SOL[key] = B.Sb @ g / n0
    return _SOL[key]


def ref(ratio, ic="L"):
    return march(ratio, 1.0 / 2048, "P", ic=ic)


def err(ratio, C, form, q=1, w=None, ic="L"):
    return float(np.linalg.norm(march(ratio, C, form, q, w, ic) - ref(ratio, ic)))


def seqd(ratio, form, q=1, w=None, ic="L"):
    xs = [march(ratio, C, form, q, w, ic) for C in CP]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]


def norm_max(ratio, C, form, q, w, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    return max(float(np.linalg.norm(gmap(B, k, form, q, w), 2)) for k in range(B.nc))


def _c(C):
    return "1/%d" % int(round(1.0 / C))


def cost_table(ratio, qs, tag=""):
    """(1)：形 P の誤差（C = 1/4 〜 1/128）と、形 Pπ(q)（C = 1/4・1/8・1/16・1/32）の誤差、同じ圧力の解きの回数（2q/C）での比。返す：比の dict。"""
    Cs = tuple(2.0 ** -j for j in range(2, 8))
    eP = {C: err(ratio, C, "P") for C in Cs + tuple(2.0 ** -j for j in range(8, 10))}
    print("%s密度比 %.0e・形 P：誤差 %s" % (tag, ratio, "、".join("C = %s〔圧力 %d 回〕%.3e" % (_c(C), int(round(2 / C)), eP[C]) for C in sorted(eP, reverse=True))))
    out = {}
    for q in qs:
        row = []
        for C in CP:
            e = err(ratio, C, "Ppi", q)
            Ceq = C / q
            if Ceq in eP:
                out[(q, C)] = e / eP[Ceq]
                row.append("C = %s〔圧力 %d 回〕%.3e（形 P・C = %s の %.2f 倍）" % (_c(C), int(round(2 * q / C)), e, _c(Ceq), e / eP[Ceq]))
            else:
                row.append("C = %s〔圧力 %d 回〕%.3e" % (_c(C), int(round(2 * q / C)), e))
        print("%s密度比 %.0e・形 Pπ(%d)：誤差 %s" % (tag, ratio, q, "、".join(row)))
    return out


def local_table(ratio, q, ws, tag=""):
    out = {}
    for w in ws:
        nm = "全体" if w is None else ("空" if w < 0 else "w = %d" % w)
        d = seqd(ratio, "Ploc", q, w)
        e = [err(ratio, C, "Ploc", q, w) for C in CP]
        out[w] = (d, e)
        print("%s密度比 %.0e・形 Ploc(%d, %s)：比 %s｜逐次の差 %s｜誤差（C = 1/4・1/8・1/16・1/32）%s｜ノルムの最大 − 1（C = 1/4）%+.1e"
              % (tag, ratio, q, nm, rlab(CP, d), "・".join("%.3e" % x for x in d), "・".join("%.3e" % x for x in e), norm_max(ratio, 0.25, "Ploc", q, w) - 1.0))
    return out


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    B = P125.get(32, 100.0, 4, 0.25)
    n = B.n
    e1 = e2 = 0.0
    r3 = [0.0, 0.0, 0.0, 0.0]
    for k in range(B.nc):
        e1 = max(e1, float(np.abs(p_loc(B, k, 4, None) - P128.umap(B, k, "Ppi", 4)).max()))
        e2 = max(e2, float(np.abs(p_loc(B, k, 4, -1) - P128.umap(B, k, "P")).max()))
        info = {}
        T = p_loc(B, k, 4, 1, info)
        dn = float(np.linalg.norm(B.D, 2))
        r3[0] = max(r3[0], float(np.linalg.norm(info["Do_mean"] @ B.Z, 2)) / dn, float(np.linalg.norm(B.D @ T, 2)) / dn)
        st = P127.Step(B, k)
        for b in range(2):
            one = np.zeros(4 * n)
            one[b * n:(b + 1) * n] = 1.0
            r3[1] = max(r3[1], float(np.abs(T @ one - one).max()))
            r3[2] = max(r3[2], float(np.abs((st.m1 * one) @ T - st.m0 * one).max() / st.m0.max()))
    ok["K1"] = e1 <= 4 * tol(100.0)
    print("(K1) 帯 ＝ 全てのセル：形 Ploc(4, 全体) − 形 Pπ(4) の写像の差の最大 %.1e（線 %.1e）  %s" % (e1, 4 * tol(100.0), "当たり" if ok["K1"] else "外れ"))
    ok["K2"] = e2 <= 4 * tol(100.0)
    print("(K2) 帯 ＝ 空：形 Ploc(4, 空) − 形 P の写像の差の最大 %.1e（線 %.1e）  %s" % (e2, 4 * tol(100.0), "当たり" if ok["K2"] else "外れ"))
    ok["K3"] = r3[0] <= 1e-9 and r3[1] <= 4 * tol(100.0) and r3[2] <= 4 * tol(100.0)
    print("(K3) 形 Ploc(4, w = 1)：`D_外⟨u⟩`・`D u₁` の残り %.1e、u の線の一様な場の像 − 1 %.1e、u の線の運動量の和の残り %.1e  %s" % (r3[0], r3[1], r3[2], "当たり" if ok["K3"] else "外れ"))
    d4 = float(np.linalg.norm(march(100.0, 1.0 / 1024, "P") - march(100.0, 1.0 / 256, "Ppi", 4)))
    ok["K4"] = d4 <= 1e-5
    print("(K4) 参照：形 P（C = 1/1024）− 形 Pπ(4)（C = 1/256）の解の差 %.2e（線 1e-5）。形 P の C = 1/1024 と 1/2048 の差 %.2e  %s"
          % (d4, float(np.linalg.norm(march(100.0, 1.0 / 1024, "P") - ref(100.0))), "当たり" if ok["K4"] else "外れ"))
    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nb = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nb >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nb, "当たり" if ok["S2 感度"] else "外れ"))
    cost_table(100.0, (2, 4, 8), "(M0) ")
    local_table(100.0, 4, (-1, 0, 1, 2, 4, None), "(M0) ")
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for ratio in (1e2, 1e3, 1e6):
        wv = max(norm_max(ratio, C, "Ploc", 4, w) - 1.0 for C in (0.25, 0.0625) for w in (0, 2)) / 4
        hit = hit and wv <= tol(ratio)
        rows.append("%.0e：%+.1e（線 %.1e）" % (ratio, wv, tol(ratio)))
    print("H0：形 Ploc(4, w = 0・2)（C = 1/4・1/16）の 1 ステップの質量のノルムの最大 − 1（÷ q）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    return res


if __name__ == "__main__":
    entry10(tools, main, {}, PRED, TOOLS, __file__)
