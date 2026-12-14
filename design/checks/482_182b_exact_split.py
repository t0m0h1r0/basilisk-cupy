"""#482 順 182 の (β)（B の #482 7676744703 の「D」の (1)。1 回。行：G2・G7 → CCD）：文書 `design/482_182_local_exponent.md` の 182.6 節の分解の、3 つの恒等式を、同じ帯の模型で確かめる。
`design/482_182_local_exponent.md` の 182.8 節。門つき（`_template.entry12`）。
**方式（同一性）**：流すのは、順 181・182 と同じ半離散の系（既に在る帯の並進の模型：N = 32・波数 4・粘性 0・格子にそろう帯・拘束つき・運ぶ値は両側の平均〔歪対称〕）の、行列の代数と、1 セルの厳密な流れ（参照と Radau）。
  **時間の形（方式）は、流さない**：分解の恒等式の確かめだけ。CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。採用の提案ではない。
式（182.6 節）：1 つの区間で質量が変わる面の集まり F_a（r 個）。`V_0 = {u : D u = 0、F_a の上で u = 0}`、`V_0^⊥` ＝ 発散 0 の空間の中での、`V_0` の M 直交の補空間。
  (1) `⟨u, v⟩_{M(t)}`（`v ∈ V_0`）は時間に依らない ⇒ `V_0^⊥` は区間の中で動かず、`V_0` の上の質量は一定。
  (2) `dim V_0^⊥` ＝「発散 0 の場を F_a に制限する写像」の階数（r 以下）。
  (3) `Z = [Z_⊥, Z_0]`、`T = diag(S_⊥(t), M_00^{1/2})` の座標で、`A_T = [[S_⊥⁻¹K_⊥⊥S_⊥⁻¹ + ½(S_⊥′S_⊥⁻¹ − S_⊥⁻¹S_⊥′), S_⊥⁻¹ B], [−Bᵀ S_⊥⁻¹, A_00]]`、`B`・`A_00` は一定：時間に依るのは `S_⊥(t)`（次元 `dim V_0^⊥`）だけ。
**見込み・読み方・打ち切り（流す前に固定。見込みの量は、試しで計算していない）**
  P1（分解）：全ての区間・区間の中の時刻 5 つで、`Z_0ᵀ M(t) Z_⊥`（÷ 大きさ）≤ 1e-12、かつ、`Z_0ᵀ M(t) Z_0` の時間による変化（÷ 大きさ）≤ 1e-12。密度比 1e3・1e6、位置 0・3/7。
  P2（次元）：`dim V_0^⊥ = 8`、r = 12（どの区間でも）。根拠（証明）：流れ関数の基底で、縁 1 つにつき、質量が変わる面は、u の面 2 列と v の面 1 列（余弦・正弦）で、その値は、節点 2 列の流れ関数の値の 1 次式。u の面の値が節点の値を決める
       （波数が 0 でない）⇒ 階数は、縁 2 つ × 節点 2 列 × 余弦・正弦 ＝ 8（質量が変わる節点の列 ＝ 順 182 の道具の行 T1 の「4・5・12・13」）。
  P3（時間に依る部分）：全ての区間・時刻 5 つで、`(A_T)_00` の時間による変化（÷ 大きさ）≤ 1e-10、`S_⊥(t) (A_T)_⊥0(t)` の時間による変化（÷ 大きさ）≤ 1e-10。
  読み方：3 本とも当たり →「182.6 節の分解は、この模型で成り立つ：時間に依る部分は 8 次元（質量が変わる面 12 個より小さい）」。1 本でも外れ →「成り立たない所」を書いて止める（182.6 節を直す）。取り直しは、しない。
  測るだけ（`decay`）：`V_0^⊥` の場の、質量が変わる節点の列からの距離（列）ごとの大きさ（M 直交の基底の、距離ごとのエネルギーの割合の、基底についての最大の平方根）。見積もり（182.2 節の (え2)：1 列ごとに `e^{−κ}` = 0.47）と並べる。
       B の「評価し直す条件」（基底が、局所に減衰して切れる事）の材料：線は置かない。
道具の行（`--tools`）
  (U1) 作り：`Z_0` は正規直交・`D Z_0 = 0`（≤ 1e-10 × 大きさ）・F_a の上で 0（≤ 1e-12）。`[Z_⊥, Z_0]` の階数 ＝ 拘束の空間の次元（64）。
  (U2) 生成子：`A_T` は歪対称（≤ 1e-9 × 大きさ）。`(T y)′` と `A_T T y` の差（≤ 1e-8 × 大きさ）。
  (U3 参照) この座標の Radau（許容 1e-13）と、順 181 の参照の差（質量のノルム）≤ 1e-8。密度比 1e3・1e6、位置 0・3/7、擾乱 L・S（4 本）。
  (S1 感度) 縁 1 つの、質量が変わる面の全て（6 成分）を F_a から外すと、`Z_0ᵀ M(t) Z_0` の時間による変化（÷ 大きさ）が 1e-6 以上（P1 の物差しが、破れを見る）。
  〔流す前の試しでの直し（開示）：S1 の最初の下書きは「面を 1 つ（2 成分）外す」。道具の行の試しで、変化 0.0・補空間の次元 8 のまま：残りの面の条件だけで、外した面の値も 0 に決まる（条件が重なっている：P2 の「12 個の面で 8 次元」と同じ事）。
   ⇒ 外す物を、縁 1 つの面の全てに替えた。**この試しの印字で、面を外した時の補空間の次元 8 を見た**（P2 の線 8 は、その前に書いてあった。P1・P3 の量は、見ていない）。〕
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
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


M182 = _load("m182_182b", "482_182_local_exponent.py")
Sys, ref_map, curl_basis, _sqrt_parts, to_u, u0_of, mnorm = M182.Sys, M182.ref_map, M182.curl_basis, M182._sqrt_parts, M182.to_u, M182.u0_of, M182.mnorm
FR = (0.05, 0.3, 0.5, 0.7, 0.95)
CONF = ((1e3, 0.0), (1e3, 3.0 / 7.0), (1e6, 0.0), (1e6, 3.0 / 7.0))


class Split:
    """区間 `[ta, tb]` の分解 `V_0 ⊕ V_0^⊥`。drop：縁 1 つの、質量が変わる面を F_a から外す（感度の行）。"""

    def __init__(self, Sy, ta, tb, drop=0):
        md, K, _KZ, _MZd = Sy.rates(ta, tb)
        self.Sy, self.md, self.ta, self.tb = Sy, md, ta, tb
        act = np.nonzero(np.abs(md) > 1e-9 * float(np.abs(md).max()))[0]
        self.r = act.size
        n = Sy.n
        if drop:
            i0 = act[0]
            act = act[~np.isin(act % n, [i0 % n, (i0 + 1) % n])]             # 縁 1 つの、質量が変わる面の全て（u の面 2 列・v の面 1 列 × 余弦・正弦）
        self.act = act
        E = np.zeros((act.size, 4 * n))
        E[np.arange(act.size), act] = 1.0
        D = Sy.B.D
        self.Z0 = null_space(np.vstack([D / float(np.abs(D).max()), E]))
        m1 = Sy.mass(0.5 * (ta + tb))
        Zk = Sy.Z
        self.Zp_ = Zk @ null_space((self.Z0.T * m1[None, :]) @ Zk)
        self.dp, self.n0 = self.Zp_.shape[1], self.Z0.shape[1]
        self.Z = np.hstack([self.Zp_, self.Z0])
        self.nz = self.dp + self.n0
        self.Zinv = np.linalg.pinv(self.Z)
        self.KZ = self.Z.T @ K @ self.Z
        self.Mpd = (self.Zp_.T * md[None, :]) @ self.Zp_
        self.M00 = (self.Z0.T * Sy.mass(ta)[None, :]) @ self.Z0
        lam, Q = np.linalg.eigh(self.M00)
        self.S0, self.S0i = (Q * np.sqrt(lam)[None, :]) @ Q.T, (Q / np.sqrt(lam)[None, :]) @ Q.T
        self._last = None

    def tco(self, t):
        """`T`・`T⁻¹`・`A_T`・`T′`・`S_⊥`（塊の対角の座標）。"""
        if self._last is not None and self._last[0] == t:
            return self._last[1]
        d, n0 = self.dp, self.n0
        Sp, Spi, Spd, _ = _sqrt_parts((self.Zp_.T * self.Sy.mass(t)[None, :]) @ self.Zp_, self.Mpd)
        z1, z2 = np.zeros((d, n0)), np.zeros((n0, d))
        T = np.block([[Sp, z1], [z2, self.S0]])
        Ti = np.block([[Spi, z1], [z2, self.S0i]])
        Td = np.block([[Spd, z1], [z2, np.zeros((n0, n0))]])
        X = Td @ Ti
        A = Ti.T @ self.KZ @ Ti + 0.5 * (X - X.T)
        self._last = (t, (T, Ti, A, Td, Sp))
        return self._last[1]


def scan(ratio, a, drop=0):
    """(ratio, a) の全ての区間・時刻で、P1〜P3 の量の最大。"""
    Sy = Sys(ratio, a)
    out = {"x": 0.0, "m00": 0.0, "a00": 0.0, "sb": 0.0, "dims": [], "rs": [], "skew": 0.0, "ode": 0.0, "u1": 0.0, "rank": []}
    rng = np.random.default_rng(5)
    for ta, tb in Sy.pieces(0.0, 1.0):
        Sp = Split(Sy, ta, tb, drop)
        out["dims"].append(Sp.dp)
        out["rs"].append(Sp.r)
        D = Sy.B.D
        out["u1"] = max(out["u1"], float(np.abs(D @ Sp.Z0).max()) / float(np.abs(D).max()), float(np.abs(Sp.Z0[Sp.act]).max()) if Sp.act.size else 0.0,
                        float(np.abs(Sp.Z0.T @ Sp.Z0 - np.eye(Sp.n0)).max()))
        sv = np.linalg.svd(Sp.Z, compute_uv=False)
        out["rank"].append(int((sv > 1e-8 * sv[0]).sum()))
        ref = None
        for f in FR:
            t = ta + f * (tb - ta)
            m = Sy.mass(t)
            sc = float(np.abs(Sp.M00).max())
            out["x"] = max(out["x"], float(np.abs((Sp.Z0.T * m[None, :]) @ Sp.Zp_).max()) / sc)
            out["m00"] = max(out["m00"], float(np.abs((Sp.Z0.T * m[None, :]) @ Sp.Z0 - Sp.M00).max()) / sc)
            if drop:
                continue
            T, Ti, A, Td, Spm = Sp.tco(t)
            d = Sp.dp
            cur = (A[d:, d:], Spm @ A[:d, d:])
            if ref is None:
                ref = cur
            out["a00"] = max(out["a00"], float(np.abs(cur[0] - ref[0]).max()) / float(np.abs(ref[0]).max()))
            out["sb"] = max(out["sb"], float(np.abs(cur[1] - ref[1]).max()) / float(np.abs(ref[1]).max()))
            out["skew"] = max(out["skew"], float(np.abs(A + A.T).max()) / float(np.abs(A).max()))
            y = rng.standard_normal(Sp.nz)
            MZ = (Sp.Z.T * m[None, :]) @ Sp.Z
            MZd = (Sp.Z.T * Sp.md[None, :]) @ Sp.Z
            yd = np.linalg.solve(MZ, (Sp.KZ - 0.5 * MZd) @ y)
            lhs = Td @ y + T @ yd
            out["ode"] = max(out["ode"], float(np.abs(lhs - A @ (T @ y)).max()) / float(np.abs(lhs).max()))
    return out


def _scan_job(arg):
    return arg, scan(*arg)


def radau_job(arg):
    ratio, a, ic = arg
    Sy = Sys(ratio, a)
    u = u0_of(Sy, ic)
    for ta, tb in Sy.pieces(0.0, 1.0):
        Sp = Split(Sy, ta, tb)
        g = Sp.tco(ta)[0] @ (Sp.Zinv @ u)
        g = solve_ivp(lambda t, y: Sp.tco(t)[2] @ y, (ta, tb), g, method="Radau", rtol=1e-13, atol=1e-15, jac=lambda t, y: Sp.tco(t)[2]).y[:, -1]
        u = Sp.Z @ (Sp.tco(tb)[1] @ g)
    Ur = np.eye(Sy.nz)
    for k in range(4):
        Ur = ref_map(Sy, k * 0.25, (k + 1) * 0.25) @ Ur
    return arg, mnorm(Sy, 1.0, u - to_u(Sy, 0.0, 1.0, Ur) @ u0_of(Sy, ic))


_SC = {}


def scans():
    import multiprocessing as mp
    if not _SC:
        with mp.get_context("fork").Pool(4) as pool:
            _SC.update(dict(pool.imap_unordered(_scan_job, [(r, a, 0) for r, a in CONF], chunksize=1)))
    return _SC


TOOLS = {
    "U1": {"長さ": "N = 32、密度比 1e3・1e6、位置 0・3/7、1 セルの全ての区間"},
    "U2": {"長さ": "N = 32、密度比 1e3・1e6、位置 0・3/7、1 セルの全ての区間、区間の中の時刻 5 つ"},
    "U3 参照": {"長さ": "N = 32、密度比 1e3（位置 3/7・擾乱 L、位置 0・擾乱 S）・1e6（位置 0・擾乱 L、位置 3/7・擾乱 S）、1 セル"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、位置 3/7、1 セルの全ての区間、区間の中の時刻 5 つ"},
}

TY = "帯の並進の模型（N = 32・拘束つき・両側の平均〔歪対称〕）の、質量が変わる面で 0 になる発散 0 の場の空間と、その M 直交の補空間への分解"
_FIX = {"格子": "N = 32・波数 4", "帯": "幅 N/4（縁 2 つ・格子にそろう）", "運ぶ値": "両側の平均", "拘束": "在る（離散の発散 0）"}
_COMMON = {
    "感度": "S1 感度",
    "時刻": "該当しない（時間発展の読みではない：区間の中の時刻 5 つでの行列の等式）",
    "床": "該当しない：代数の等式（丸めとの比べは、線 1e-12・1e-10 と、感度の行の 1e-6 以上）",
    "型": [TY],
    "固定": dict(_FIX),
    "軸": {"密度比": [1e3, 1e6], "位置": [0.0, 3.0 / 7.0]},
    "参照": "無い：行列の等式（参照の解との差を読まない）",
    "切り方": "無い：行列の全ての成分の最大",
}

PRED = {
    "P1（182.6 節の (1)(2)：証明）`V_0` と補空間の間の質量は 0、`V_0` の上の質量は時間に依らない": dict(
        _COMMON, 線="全ての区間・時刻 5 つ：`Z_0ᵀ M(t) Z_⊥`（÷ 大きさ）≤ 1e-12、`Z_0ᵀ M(t) Z_0` の変化（÷ 大きさ）≤ 1e-12",
        見積もり="式の形から 0（`V_0` の場は、質量が変わる面で 0）。丸めは 1e-16 × 条件の数（密度比 1e6 でも、`Z_0` は正規直交で、質量の大きさで割るので 1e-13 以下）",
        退化="無い", 最小={TY: "該当しない：見積もりではなく、式の形（質量が変わる面で 0 の場との内積）"}),
    "P2（182.6 節の (2)：数え上げの証明）補空間の次元は 8、質量が変わる面は 12": dict(
        _COMMON, 線="どの区間でも `dim V_0^⊥ = 8`、r = 12",
        見積もり="縁 2 つ × 節点 2 列 × 余弦・正弦 ＝ 8（u の面 2 列と v の面 1 列の値は、節点 2 列の流れ関数の値の 1 次式で、u の面の値が節点の値を決める）",
        退化="無い", 最小={TY: "該当しない：数え上げの証明（流れ関数の基底で、面 3 列の値は節点 2 列の値の 1 次式）。質量が変わる節点の列が 4・5・12・13 である事は、順 182 の道具の行 T1 の記録"}),
    "P3（182.6 節の (3)：証明）生成子の、時間に依る部分は `S_⊥(t)` だけ": dict(
        _COMMON, 線="全ての区間・時刻 5 つ：`(A_T)_00` の変化（÷ 大きさ）≤ 1e-10、`S_⊥(t) (A_T)_⊥0(t)` の変化（÷ 大きさ）≤ 1e-10",
        見積もり="式の形から 0（`T` が塊の対角で、`V_0` の塊が一定）。丸めは、`S_⊥` の条件の数（密度比 1e6 で 1e3）× 1e-16 × 行列の大きさ：1e-12 の程度",
        退化="無い", 最小={TY: "該当しない：見積もりではなく、式の形（182.6 節の (3) の 2 行）"}),
}


def tools():
    import multiprocessing as mp
    ok = {}
    sc = scans()
    u1 = max(v["u1"] for v in sc.values())
    ranks = sorted({x for v in sc.values() for x in v["rank"]})
    ok["U1"] = u1 <= 1e-10 and ranks == [Sys(1e3, 0.0).nz]
    print("(U1) `Z_0`：`D Z_0`（÷ 大きさ）・F_a の上の値・正規直交性の最大 %.1e、`[Z_⊥, Z_0]` の階数 %s（拘束の空間の次元 %d）  %s" % (u1, ranks, Sys(1e3, 0.0).nz, "当たり" if ok["U1"] else "外れ"), flush=True)
    sk, od = max(v["skew"] for v in sc.values()), max(v["ode"] for v in sc.values())
    ok["U2"] = sk <= 1e-9 and od <= 1e-8
    print("(U2) `A_T + A_Tᵀ`（÷ 大きさ）%.1e、`(T y)′` と `A_T T y` の差 %.1e  %s" % (sk, od, "当たり" if ok["U2"] else "外れ"), flush=True)
    jobs = [(1e3, 3.0 / 7.0, "L"), (1e3, 0.0, "S"), (1e6, 0.0, "L"), (1e6, 3.0 / 7.0, "S")]
    with mp.get_context("fork").Pool(4) as pool:
        rad = dict(pool.imap_unordered(radau_job, jobs, chunksize=1))
    dr = max(rad.values())
    ok["U3 参照"] = dr <= 1e-8
    print("(U3 参照) この座標の Radau − 順 181 の参照：%s（最大 %.1e。線 1e-8）  %s" % ("｜".join("%g・%.2f・%s %.1e" % (k[0], k[1], k[2], rad[k]) for k in jobs), dr, "当たり" if ok["U3 参照"] else "外れ"), flush=True)
    sd = scan(1e3, 3.0 / 7.0, drop=1)
    ok["S1 感度"] = sd["m00"] >= 1e-6
    print("(S1 感度) 縁 1 つの、質量が変わる面の全てを外した時の、`Z_0ᵀ M(t) Z_0` の変化（÷ 大きさ）%.1e（1e-6 以上）、補空間の次元 %s  %s" % (sd["m00"], sorted(set(sd["dims"])), "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def main():
    keys = list(PRED)
    sc = scans()
    x, m00 = max(v["x"] for v in sc.values()), max(v["m00"] for v in sc.values())
    h1 = x <= 1e-12 and m00 <= 1e-12
    print("P1：`Z_0ᵀ M(t) Z_⊥`（÷ 大きさ）の最大 %.1e、`Z_0ᵀ M(t) Z_0` の変化（÷ 大きさ）の最大 %.1e（線 1e-12）｜組ごと：%s  %s" % (
        x, m00, "、".join("%g・%.2f %.1e・%.1e" % (k[0], k[1], sc[k]["x"], sc[k]["m00"]) for k in sorted(sc)), "当たり" if h1 else "外れ"))
    dims = sorted({d for v in sc.values() for d in v["dims"]})
    rs = sorted({r for v in sc.values() for r in v["rs"]})
    h2 = dims == [8] and rs == [12]
    print("P2：補空間の次元 %s（線 8）、質量が変わる面の数 r %s（線 12）｜区間の数：%s  %s" % (dims, rs, "、".join("%g・%.2f %d" % (k[0], k[1], len(sc[k]["dims"])) for k in sorted(sc)), "当たり" if h2 else "外れ"))
    a00, sb = max(v["a00"] for v in sc.values()), max(v["sb"] for v in sc.values())
    h3 = a00 <= 1e-10 and sb <= 1e-10
    print("P3：`(A_T)_00` の変化（÷ 大きさ）の最大 %.1e、`S_⊥ (A_T)_⊥0` の変化（÷ 大きさ）の最大 %.1e（線 1e-10）｜組ごと：%s  %s" % (
        a00, sb, "、".join("%g・%.2f %.1e・%.1e" % (k[0], k[1], sc[k]["a00"], sc[k]["sb"]) for k in sorted(sc)), "当たり" if h3 else "外れ"))
    return {keys[0]: bool(h1), keys[1]: bool(h2), keys[2]: bool(h3)}


def measure_decay():
    """測るだけ（182.8 節）：`V_0^⊥` の場の、質量が変わる節点の列からの距離（列）ごとの大きさ。位置 0・区間 [0, 1]・時刻 0.5。"""
    import math
    kt = 2.0 * math.sin(math.pi / 8.0)
    kap = math.acosh(1.0 + kt * kt / 2.0)
    print("見積もり（182.2 節の (え2)）：1 列ごとに `e^{−κ}` ＝ %.3f（κ = %.3f）" % (math.exp(-kap), kap))
    for ratio in (1e3, 1e6):
        Sy = Sys(ratio, 0.0)
        n = Sy.n
        Sp = Split(Sy, 0.0, 1.0)
        m = Sy.mass(0.5)
        Cb = curl_basis(Sy.B)
        cmax = float(np.abs(Cb).max())
        nodes = [c for c in range(n) if float(np.abs(Cb[Sp.act][:, 2 * c:2 * c + 2]).max()) > 1e-9 * cmax]
        lam, Q = np.linalg.eigh((Sp.Zp_.T * m[None, :]) @ Sp.Zp_)
        Qb = Sp.Zp_ @ (Q / np.sqrt(lam)[None, :])                           # M 直交（ノルム 1）の基底
        col = np.tile(np.arange(n), 4)
        isu = np.repeat(np.array([True, True, False, False]), n)
        # 面の列の位置：u の面は列 c、v の面は列 c + 1/2。距離 ＝ いちばん近い、質量が変わる節点の列までの距離（周期）
        pos = np.where(isu, col.astype(float), col + 0.5)
        dist = np.min([np.minimum(np.abs(pos - c), n - np.abs(pos - c)) for c in nodes], axis=0)
        outs = []
        prev = None
        for d0 in range(0, 9):
            sel = (dist >= d0 - 1e-9) & (dist < d0 + 1.0 - 1e-9)
            val = float(np.sqrt(np.max(np.sum(m[sel, None] * Qb[sel] ** 2, axis=0)))) if sel.any() else 0.0
            outs.append("%d：%.2e%s" % (d0, val, "" if prev in (None, 0.0) else "（前の %.2f 倍）" % (val / prev)))
            prev = val
        print("密度比 %g（質量が変わる節点の列 %s・補空間の次元 %d）：距離（列）ごとの、質量のノルムの割合の最大：%s" % (ratio, "・".join(map(str, nodes)), Sp.dp, "｜".join(outs)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"decay": measure_decay}, PRED, TOOLS, __file__)
