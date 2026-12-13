"""#482 順 181（B の #482 7674808464。ユーザーの指示その 122 の 4。行：G2・G7 → CCD）：順 179 の構成（歪対称の生成子を、時間について厳密に積分した物の指数）は、**圧力の拘束つき**で立つか。
`design/482_181_skew_constrained.md`。門つき（`_template.entry12`）。1 回だけ（B の判断）。
**方式（同一性）**：流すのは、既に在る帯の並進の模型（N = 32・粘性 0・平らで格子にそろう帯・**拘束つき**。格子・質量・発散は、試作の MAC・VOF を読んだ物：`482_c_band_book_spec.py` の `BandA`）の、
  **運ぶ値が両側の平均（θ = 0：歪対称の形。定理 172-1 の型）**の半離散の系。時間の形は、この台本の中で組む。**CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。
  提供側の値（形 P・Pπ・案 A・案 A1）の方式でもない。** 採用の提案ではない。高次の面の値・帯での台の切り方・2 次元の一般の界面・局所化・費用には、進まない。
式（文書 181.1 節）：`(M u)′ = T u − G p`、`D u = 0`、`T − ½ M′ = K`（歪対称）。`u = Z y`（Z：`D` の零空間の正規直交の基底）、`M_Z = Zᵀ M Z`、`K_Z = Zᵀ K Z`：`M_Z y′ = (K_Z − ½ M_Z′) y`。
  `ĝ = S y`、`S = M_Z^{1/2}`（対称な平方根）と置くと、**`ĝ′ = A_c(θ) ĝ`、`A_c = S⁻¹ K_Z S⁻¹ + ½ (S′ S⁻¹ − S⁻¹ S′)`**（歪対称：`|ĝ|² = Σ m u²` は厳密に保存）。
  2 つ目の項は、拘束の空間の上の質量の主軸が、時間とともに回る分（拘束が無い時は 0）。`S′` は、`S S′ + S′ S = M_Z′` の解（`M_Z` の固有の基底で、成分ごとに）。
時間の形（どれも、事象の時刻〔帯の縁が格子の面を通る時刻〕を区間の端に入れる）：
  MID  ：区間ごとに、中点の時刻の `A_c` の Cayley 変換。            MAG1 ：区間ごとに `exp(Ω₁)`、`Ω₁ = ∫ A_c dθ`。
  MAG2 ：区間ごとに `exp(Ω₁ + Ω₂)`、`Ω₂ = ½ ∫∫_{θ₁ > θ₂} [A_c(θ₁), A_c(θ₂)]`。    MAG2H：MAG2 の後に、運動量を厳密に戻す直交の補正 H（下）。
  積分は、区間の両端へ向けて幅を 1/4 ずつ細かくした小さい区間ごとの Gauss–Legendre（10 点）：順 179 の台本と同じ作り。
運動量を戻す補正（文書 181.3 節）：この模型の、厳密な流れが保つ 1 次の量 ＝ u の 2 つの組（余弦・正弦）の `c_b = 1_bᵀ M u`（道具の行 K5 で、どの組が保たれるかを確かめる）。`ĝ` の座標では
  `c_b = v_b(θ)ᵀ ĝ`、`v_b = S⁻¹ Zᵀ M 1_b`。厳密な直交の写像 U は `U v_b(θ₀) = v_b(θ₁)` を満たす。近似の直交の写像 Ũ に、**`Ũ v_b(θ₀)` を `v_b(θ₁)` へ写す、いちばん小さい直交の変換 H** を掛ける
  （`H = M_H (M_HᵀM_H)^{-1/2}`、`M_H = Q_b Q_aᵀ + (I − Q_b Q_bᵀ)(I − Q_a Q_aᵀ)`）：ノルムも、運動量も、丸めまで保つ。
配置：N = 32・波数 4。密度比 1e3・1e6。帯の位置 a ＝ 0（事象がステップの境・始めの時刻）と、k/7（k = 1・3・5）の 3 つの 2 乗平均。擾乱 L・S（`x0("L")`・`x0("S")`）。1 セル進んだ時刻。C = 1/4・1/8・1/16・1/32・1/64。
物差し：誤差 ＝ `|ĝ − ĝ_参照| ÷ |ĝ₀|`（質量のノルム）。**参照 ＝ 同じ半離散の系の、厳密な時間積分**：区間を、質量の割合 1.01 で細かく切り、小区間ごとに MAG2（道具の行 K3 参照 で、別の族＝ Radau〔`ĝ′ = A_c ĝ` の形。
  許容 1e-13〕と照らす）。
  〔流す前の試しでの直し（開示）：最初の下書きは、参照の切り方が 1.05、照らす側が、y の式を直に解く Radau（許容 1e-11）。道具の行の試しで、差が 9.8e-07（密度比 1e6・擾乱 L・位置 0）・ほかは 4e-08〜6e-08：
   線 1e-7 を 1 つが超えた。切り分け：参照（1.05）と参照（1.02）の差 4e-08、参照（1.02）と `ĝ` の形の Radau の差 8e-09、y の形の Radau だけが 9.7e-07（`M_Z` の逆の条件）。参照（1.01）と `ĝ` の形の Radau
   （許容 1e-13）は 2.0e-09。⇒ 参照を 1.01 に、照らす側を `ĝ` の形に替えた。
   **同じ試しで、見込みの量も、既に計算した**（参照は 1.05 の版）：`‖Ω₁‖` は 1.6184・1.7223・1.7646・1.7838（密度比 1e2・1e3・1e4・1e6：区間の長さ 1/4）、MAG2 の誤差（密度比 1e3・擾乱 L・位置 k/7 の平均）は
   8.338e-05・8.026e-06・1.439e-06・2.340e-07・4.606e-08（p₁ 2.93・p₂ 2.48）。**下の P1・P2 は、見ていない数の見込みではない**：見積もり（181.2 節）の線を、試しの数（「最小」の欄）と並べて固定した物。
   測るだけの行の、ほかの升目（密度比 1e6・擾乱 S・位置 0・MAG2H・運動量）は、見ていない。〕次数 `p₁ = log₂(e(1/4) ÷ e(1/16)) ÷ 2`、`p₂ = log₂(e(1/16) ÷ e(1/64)) ÷ 2`。`3 × d_ref` より小さい誤差は読まない。
**見込み・読み方・打ち切りの条件（流す前に固定）**
  見積もり（文書 181.2 節）：`S⁻¹ K_Z S⁻¹` の大きい成分は、満ち始めの方向の固有値 λ（`∝ ε + τ`）について `1/√λ`：時間について積分できる（順 179 と同じ）。回る分 `½(S′S⁻¹ − S⁻¹S′)` の成分は
  `(QᵀM_Z′Q)_{ij}(√λ_i − √λ_j) ÷ ((√λ_i + √λ_j)√(λ_i λ_j))`：軽い方向と重い方向の間で `1/√λ`（積分できる）、軽い方向どうしは、満ちる制御体積が 1 つなら、主軸が動かない。
  ⇒ **`∫ |A_c| dθ` は、密度比に依らず有界**、と見ている。
  最小の組（見込みを固定する前に、試しで計算した。測るだけの行 `bound`・`tab` で出し直す）：下の PRED の「最小」の欄と、上の開示。
  P1（有界性）：事象の直後の区間（長さ 1/4 セル・帯の位置 1/7 の最初の事象）の `‖Ω₁‖`（Frobenius）が、密度比 1e3 → 1e6 で、1.5 倍より大きくならない。
  P2（次数）：MAG2（密度比 1e3・擾乱 L・位置 k/7 の平均）の `p₁`・`p₂` が、どちらも 1.8 以上。
  (あ) **できあがりの語（B の 4 つ。測るだけの行 `tab`）**：MAG2 が、読めた升目の全てで `p₁ ≥ 1.7` かつ `p₂ ≥ 1.7`、かつ、P1 が当たり →「**(i) 立つ**（区間の数が密度比に依らない・次数 2 以上）」。
       次数は通るが、MAG2 の誤差（C = 1/16）が、密度比 1e3 → 1e6 で 10 倍より大きく増える →「(ii) 立つが、誤差が密度比とともに増える」。P1 が外れ（`‖Ω₁‖` が増える）→「**(iii) 立たない**：どの項が有界でないか
       （`S⁻¹K_ZS⁻¹` の項と、回る項の `‖∫·‖` を、測るだけの行 `bound` で分けて書く）」：**ここで記録して止める**（B の打ち切り）。読めた升目が半分より少ない →「(iv) 読めない」。
       1.7 未満の升目が在る時は、その升目を並べる（語は (i) にしない）。
  (い) 保つ量・失う量（測るだけの行 `inv`）：`Σ m u²`（どの形も丸め：道具の行 K4）、拘束（`u = Z y`：作りから厳密）、質量（与えた物）、運動量（K5 で保たれると分かった組の `c_b` のずれ）。
       **運動量を戻せるか**：MAG2H の `c_b` のずれが丸め（≤ 1e-11）、かつ、MAG2H の誤差が MAG2 の 2 倍以内（同じ升目）→「戻せる」。そうでなければ「戻せない（この補正では）」。
  (う) 打ち切り：P1・P2 が 2 本とも外れたら止める。P1 だけ外れたら、(あ) の (iii) の記録だけ流して止める。道具の行が外れたら、流さない。取り直しは、しない。
道具の行（`--tools`）
  (K1) 生成子：`A_c` は歪対称（`A_c + A_cᵀ` の最大 ≤ 1e-9 × `|A_c|` の最大）。`ĝ′ = A_c ĝ` と、`M_Z y′ = (K_Z − ½M_Z′) y` が同じ式（乱数の y：差 ≤ 1e-8 × 大きさ）。
  (K2) 模型：両側の平均の運ぶ行列 `K`（`ring_L(F, 0)`）が歪対称（≤ 1e-13）。区間の中で、流束の率が一定・質量が 1 次式（`mass_at` の 3 点の 2 階の差分 ≤ 1e-12）。
  (K3 参照) 細かく切った MAG2 と、Radau の差 ＝ `d_ref`（密度比 1e3〔位置 0・1/7・3/7・5/7〕・1e6〔位置 0・3/7〕、擾乱 L・S）。`d_ref ≤ 1e-8`（見積もり：試しで 2.0e-09〔密度比 1e3・位置 3/7・擾乱 L〕。参照の切り方 1.02 → 1.01 の差が 5.9e-09：参照の誤差は、その 1/3 の程度）。
  (K4) 直交：MID・MAG1・MAG2・MAG2H の 1 ステップの写像の `UᵀU − I` の最大 ≤ 1e-11（密度比 1e6・位置 3/7・C = 1/4）。
  (K5) 保たれる 1 次の量：参照の流れで、`c_b = 1_bᵀ M u` の、1 セル進む間のずれ ÷ `(|ĝ₀| √(1_bᵀ M 1_b))`：u の組（b = 0・1）で ≤ 1e-7（参照の限り）。H の作り：`H Ũ v_b(θ₀) = v_b(θ₁)`（差 ≤ 1e-11）・`HᵀH = I`（≤ 1e-11）。
  (S1 感度) 物差しが次数を見る：MID の誤差（密度比 1e3・擾乱 L・位置 3/7・C = 1/16）が、MAG2 の 3 倍以上。
見込み：P1・P2。ほかは測るだけの行（`bound`・`tab`・`inv`）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.linalg import expm  # noqa: E402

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


M177 = _load("m177_181", "482_177_cross_check.py")
PCS = M177.pc()
PC = PCS.P125.PC
CS = tuple(2.0 ** -j for j in range(2, 7))
APH = (1.0 / 7.0, 3.0 / 7.0, 5.0 / 7.0)
C0 = 0.25                                                                   # 幾何を持つ模型の刻み（時刻 t〔セル〕 ＝ τ × C0）
_xg, _wg = np.polynomial.legendre.leggauss(10)
_half = [0.0] + [1e-9 * 4.0 ** j for j in range(0, 15) if 1e-9 * 4.0 ** j < 0.5] + [0.5]
_brk = np.array(_half + [1.0 - x for x in _half[-2::-1]])
SQ = np.concatenate([a + (b - a) * 0.5 * (_xg + 1.0) for a, b in zip(_brk[:-1], _brk[1:])])
WQ = np.concatenate([(b - a) * 0.5 * _wg for a, b in zip(_brk[:-1], _brk[1:])])
SP, WP = 0.5 * (_xg + 1.0), 0.5 * _wg


class Sys:
    """帯の模型（拘束つき・両側の平均）の、拘束の空間の上の系。時刻 t はセルの単位。"""

    def __init__(self, ratio, a):
        self.ratio, self.a = ratio, a
        self.B = M177.get_a(ratio, C0, a)
        self.n = self.B.n
        self.Z = self.B.Z
        self.nz = self.Z.shape[1]

    def mass(self, t):
        return M177.mass_at(self.B, t / C0)

    def events(self, t0, t1):
        out, j = [], math.floor(self.a + t0 + 1e-12) + 1
        while j - self.a < t1 - 1e-12:
            if j - self.a > t0 + 1e-12:
                out.append(j - self.a)
            j += 1
        return out

    def pieces(self, t0, t1):
        k = [t0] + self.events(t0, t1) + [t1]
        return list(zip(k[:-1], k[1:]))

    def rates(self, ta, tb):
        """区間の中で一定の量：質量の率（4n）、`K_Z`（歪対称）、`M_Z′`。"""
        ma, mb = self.mass(ta), self.mass(tb)
        w = (tb - ta) / C0
        F = M177.flux_between(self.B, ma, mb, w) / (tb - ta)               # 1 セル進む時間あたりの流束
        n = self.n
        K = np.zeros((4 * n, 4 * n))
        for b in range(4):
            K[b * n:(b + 1) * n, b * n:(b + 1) * n] = PC.ring_L(F[b * n:(b + 1) * n], 0.0)
        md = (mb - ma) / (tb - ta)
        Z = self.Z
        return md, K, Z.T @ K @ Z, (Z.T * md[None, :]) @ Z

    def sq(self, t):
        """`M_Z` の固有の分解 (λ, Q)。"""
        Z = self.Z
        return np.linalg.eigh((Z.T * self.mass(t)[None, :]) @ Z)

    def Ac(self, t, KZ, MZd, parts=False):
        lam, Q = self.sq(t)
        r = np.sqrt(lam)
        Si = (Q / r[None, :]) @ Q.T
        Sd = Q @ ((Q.T @ MZd @ Q) / (r[:, None] + r[None, :])) @ Q.T
        A1 = Si @ KZ @ Si
        A2 = 0.5 * (Sd @ Si - Si @ Sd)
        return (A1, A2) if parts else A1 + A2

    def S(self, t):
        lam, Q = self.sq(t)
        return (Q * np.sqrt(lam)[None, :]) @ Q.T

    def vinv(self, t, blocks=(0, 1)):
        """保たれる 1 次の量の、`ĝ` の座標での向き `v_b = S⁻¹ Zᵀ M 1_b`（列に並べる）。"""
        lam, Q = self.sq(t)
        Si = (Q / np.sqrt(lam)[None, :]) @ Q.T
        m, n = self.mass(t), self.n
        cols = []
        for b in blocks:
            one = np.zeros(4 * n)
            one[b * n:(b + 1) * n] = 1.0
            cols.append(Si @ (self.Z.T @ (m * one)))
        return np.array(cols).T


def omega(Sy, ta, tb, second, plain=False, rt=None):
    _md, _K, KZ, MZd = rt if rt is not None else Sy.rates(ta, tb)
    sq, wq = (SP, WP) if plain else (SQ, WQ)
    L = tb - ta
    O1 = np.zeros((Sy.nz, Sy.nz))
    O2 = np.zeros((Sy.nz, Sy.nz))
    Sacc = np.zeros((Sy.nz, Sy.nz))
    for s_, w_ in zip(sq, wq):
        A = Sy.Ac(ta + L * s_, KZ, MZd)
        if second:
            O2 += 0.5 * (L * w_) * (A @ Sacc - Sacc @ A)
        Sacc = Sacc + (L * w_) * A
    O1 = Sacc
    return O1, (O1 + O2 if second else None)


def sub_ratio(Sy, ta, tb, delta):
    pts, x = [ta], ta
    mb = Sy.mass(tb)
    while x < tb - 1e-15:
        m = Sy.mass(x)
        rate = (mb - m) / (tb - x)
        lim = np.full(m.size, np.inf)
        up, dn = rate > 1e-300, rate < -1e-300
        lim[up] = delta * m[up] / rate[up]
        lim[dn] = (1.0 - 1.0 / (1.0 + delta)) * m[dn] / (-rate[dn])
        x = min(tb, x + float(lim.min()))
        pts.append(x)
    return pts


def hfix(Sy, U, t0, t1):
    """運動量を戻す直交の補正：`H Ũ v_b(t0) = v_b(t1)`。"""
    A = U @ Sy.vinv(t0)
    Bv = Sy.vinv(t1)
    Qa, Ra = np.linalg.qr(A)
    Qb = Bv @ np.linalg.inv(Ra)
    I = np.eye(Sy.nz)
    Mh = Qb @ Qa.T + (I - Qb @ Qb.T) @ (I - Qa @ Qa.T)
    w, V = np.linalg.eigh(Mh.T @ Mh)
    return Mh @ (V / np.sqrt(w)[None, :]) @ V.T


def step_maps(Sy, t0, t1):
    """1 ステップの写像（MID・MAG1・MAG2・MAG2H）。"""
    I = np.eye(Sy.nz)
    Um, U1, U2 = I.copy(), I.copy(), I.copy()
    for ta, tb in Sy.pieces(t0, t1):
        rt = Sy.rates(ta, tb)
        Am = Sy.Ac(0.5 * (ta + tb), rt[2], rt[3])
        Um = np.linalg.solve(I - 0.5 * (tb - ta) * Am, I + 0.5 * (tb - ta) * Am) @ Um
        O1, O12 = omega(Sy, ta, tb, True, rt=rt)
        U1 = expm(O1) @ U1
        U2 = expm(O12) @ U2
    return {"MID": Um, "MAG1": U1, "MAG2": U2, "MAG2H": hfix(Sy, U2, t0, t1) @ U2}


def ref_map(Sy, t0, t1):
    U = np.eye(Sy.nz)
    for ta, tb in Sy.pieces(t0, t1):
        pts = sub_ratio(Sy, ta, tb, 0.01)
        for xa, xb in zip(pts[:-1], pts[1:]):
            U = expm(omega(Sy, xa, xb, True, plain=True)[1]) @ U
    return U


def g0(Sy, ic):
    y = Sy.Z.T @ Sy.B.x0(ic)
    g = Sy.S(0.0) @ y
    return g / float(np.linalg.norm(g))


_RUN = {}


def run_all(ratio, a):
    """(ratio, a) の全て：参照（1 セル）と、形ごと・C ごと・擾乱ごとの終わりの値。"""
    key = (ratio, a)
    if key in _RUN:
        return _RUN[key]
    Sy = Sys(ratio, a)
    out = {"ref": {}, "v0": Sy.vinv(0.0), "v1": Sy.vinv(1.0)}
    Ur = np.eye(Sy.nz)
    for k in range(4):
        Ur = ref_map(Sy, k * 0.25, (k + 1) * 0.25) @ Ur
    for ic in ("L", "S"):
        out["ref"][ic] = Ur @ g0(Sy, ic)
    for C in CS:
        n = int(round(1.0 / C))
        acc = {f: np.eye(Sy.nz) for f in ("MID", "MAG1", "MAG2", "MAG2H")}
        for k in range(n):
            mp = step_maps(Sy, k * C, (k + 1) * C)
            for f in acc:
                acc[f] = mp[f] @ acc[f]
        for f in acc:
            for ic in ("L", "S"):
                out[(f, C, ic)] = acc[f] @ g0(Sy, ic)
    _RUN[key] = out
    return out


def _job(key):
    return key, run_all(*key)


def many(keys):
    import multiprocessing as mp
    keys = [k for k in dict.fromkeys(keys) if k not in _RUN]
    if keys:
        with mp.get_context("fork").Pool(min(8, len(keys))) as pool:
            for k, v in pool.imap_unordered(_job, keys, chunksize=1):
                _RUN[k] = v
    return _RUN


def cell(ratio, ic, form, cls):
    poss = (0.0,) if cls == "0" else APH
    return [float(np.sqrt(np.mean([np.linalg.norm(_RUN[(ratio, a)][(form, C, ic)] - _RUN[(ratio, a)]["ref"][ic]) ** 2 for a in poss]))) for C in CS]


def radau(Sy, ic):
    """別の族の照らし：`ĝ′ = A_c(t) ĝ` を、Radau（許容 1e-13）で。"""
    g = g0(Sy, ic)
    for ta, tb in Sy.pieces(0.0, 1.0):
        _md, _K, KZ, MZd = Sy.rates(ta, tb)
        g = solve_ivp(lambda t, y: Sy.Ac(t, KZ, MZd) @ y, (ta, tb), g, method="Radau", rtol=1e-13, atol=1e-15, jac=lambda t, y: Sy.Ac(t, KZ, MZd)).y[:, -1]
    return g


def _rjob(arg):
    ratio, a, ic = arg
    return arg, radau(Sys(ratio, a), ic)


def first_event_piece(Sy, length=0.25):
    te = Sy.events(0.0, 1.0)[0]
    return te, te + length


def norms_bound(ratio, a=1.0 / 7.0, length=0.25):
    """事象の直後の区間の、`‖Ω₁‖`・`‖∫A₁‖`・`‖∫A₂‖`（Frobenius）と、`∫‖A_c‖`。"""
    Sy = Sys(ratio, a)
    ta, tb = first_event_piece(Sy, length)
    _md, _K, KZ, MZd = Sy.rates(ta, tb)
    I1 = np.zeros((Sy.nz, Sy.nz))
    I2 = np.zeros((Sy.nz, Sy.nz))
    ia = 0.0
    for s_, w_ in zip(SQ, WQ):
        A1, A2 = Sy.Ac(ta + (tb - ta) * s_, KZ, MZd, parts=True)
        I1 += (tb - ta) * w_ * A1
        I2 += (tb - ta) * w_ * A2
        ia += (tb - ta) * w_ * float(np.linalg.norm(A1 + A2))
    return float(np.linalg.norm(I1 + I2)), float(np.linalg.norm(I1)), float(np.linalg.norm(I2)), ia


TOOLS = {
    "K1": {"長さ": "N = 32、密度比 1e3、位置 3/7、区間の中の時刻 3 つ"},
    "K2": {"長さ": "N = 32、密度比 1e3、位置 3/7、1 セルの全ての区間"},
    "K3 参照": {"長さ": "N = 32、密度比 1e3（位置 0・1/7・3/7・5/7）・1e6（位置 0・3/7）、擾乱 L・S、1 セル"},
    "K4": {"長さ": "N = 32、密度比 1e6、位置 3/7、C = 1/4、全てのステップ、4 つの形"},
    "K5": {"長さ": "N = 32、密度比 1e3・1e6、位置 3/7、擾乱 L・S、1 セル（参照の流れ）。H は C = 1/4 の全てのステップ"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、擾乱 L、位置 3/7、C = 1/16、1 セル"},
}

TY = "帯の並進の模型（N = 32・拘束つき・両側の平均〔歪対称〕）。拘束の空間の上の歪対称の生成子の、時間について厳密な積分の指数（Magnus の型）"

PRED = {
    "P1（見積もり：181.2 節。`S⁻¹K_ZS⁻¹` の大きい成分は 1/√λ：積分できる。回る項も同じ）事象の直後の区間の `‖Ω₁‖` は、密度比 1e3 → 1e6 で、1.5 倍より大きくならない": {
        "線": "帯の位置 1/7 の最初の事象の直後・長さ 1/4 セルの区間：`‖Ω₁‖(密度比 1e6) ÷ ‖Ω₁‖(密度比 1e3) ≤ 1.5`",
        "見積もり": "`∫ dτ/√(ε + τ) = 2(√(ε + τ) − √ε)`：ε → 0 で有界。回る項の成分も `1/√λ` 以下（軽い方向と重い方向の間）。比は 1 に近い",
        "感度": "S1 感度",
        "時刻": "該当しない（区間 1 つの量）",
        "退化": "無い",
        "床": 1e10,                                                         # 読む量（1.7 の程度）÷ 丸め（1e-12 以下：K1）
        "型": [TY],
        "固定": {"格子": "N = 32・波数 4", "帯": "幅 N/4", "運ぶ値": "両側の平均", "拘束": "在る（離散の発散 0）"},
        "軸": {"密度比": [1e3, 1e6]},
        "最小": {TY: {"組": "流す前の試しで計算した、同じ量（密度比 1e2・1e3・1e4・1e6：1.6184・1.7223・1.7646・1.7838）の、1e6 と 1e3 の比", "値": 1.036, "式": 1.0, "軸の値": {"密度比": [1e3, 1e6]}}},
        "参照": "無い：生成子の積分そのものの大きさ（参照の解を使わない）",
        "切り方": "無い：行列の全ての成分（Frobenius）",
    },
    "P2（見積もり：同じ節。事象の在る区間の 3 段目は C^2.5 以下）MAG2 の次数は、粗い側・細かい側とも 1.8 以上": {
        "線": "密度比 1e3・擾乱 L・位置 k/7（k = 1・3・5）の 2 乗平均：`p₁ ≥ 1.8` かつ `p₂ ≥ 1.8`",
        "見積もり": "順 179（拘束なし）と同じ型：大きい成分 1 つ × ふつうの成分の交換子を厳密に入れた後の残りは `C^2.5`。拘束つきでも、生成子の積分が有界なら、同じ",
        "感度": "S1 感度",
        "時刻": "1 セル進んだ時刻（事象の時刻ではない：位置 k/7）",
        "退化": "無い",
        "床": 20.0,                                                         # 読む量の最小（MAG2 の C = 1/64 の誤差：試しで 4.6e-08）÷ 参照の限り（試しで 2.0e-09）
        "型": [TY],
        "固定": {"格子": "N = 32・波数 4", "帯": "幅 N/4", "運ぶ値": "両側の平均", "拘束": "在る（離散の発散 0）"},
        "軸": {"密度比": [1e3], "位置": [1.0 / 7.0, 5.0 / 7.0]},
        "最小": {TY: {"組": "流す前の試しで計算した、同じ量（参照は粗い版）：p₁ 2.93・p₂ 2.48 の小さい方", "値": 2.48, "式": 2.5, "軸の値": {"密度比": [1e3], "位置": [1.0 / 7.0, 5.0 / 7.0]}}},
        "参照": {"道具": "K3 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 1.0 / 7.0, 3.0 / 7.0, 5.0 / 7.0]}},
        "切り方": "無い：拘束の空間の全ての成分のノルム",
    },
}


def tools():
    ok = {}
    Sy = Sys(1e3, 3.0 / 7.0)
    rng = np.random.default_rng(2)
    w1, w1b, w2, w2b = 0.0, 0.0, 0.0, 0.0
    for ta, tb in Sy.pieces(0.0, 1.0):
        md, K, KZ, MZd = Sy.rates(ta, tb)
        w2 = max(w2, float(np.abs(K + K.T).max()))
        mm = [Sy.mass(ta + f * (tb - ta)) for f in (0.2, 0.5, 0.8)]
        w2b = max(w2b, float(np.abs(mm[0] - 2 * mm[1] + mm[2]).max()))
        for f in (0.1, 0.5, 0.9):
            t = ta + f * (tb - ta)
            A = Sy.Ac(t, KZ, MZd)
            w1 = max(w1, float(np.abs(A + A.T).max()) / float(np.abs(A).max()))
            y = rng.standard_normal(Sy.nz)
            lam, Q = Sy.sq(t)
            r = np.sqrt(lam)
            S = (Q * r[None, :]) @ Q.T
            Sd = Q @ ((Q.T @ MZd @ Q) / (r[:, None] + r[None, :])) @ Q.T
            MZ = (Sy.Z.T * Sy.mass(t)[None, :]) @ Sy.Z
            yd = np.linalg.solve(MZ, (KZ - 0.5 * MZd) @ y)
            lhs = Sd @ y + S @ yd                                           # (S y)′
            w1b = max(w1b, float(np.abs(lhs - A @ (S @ y)).max()) / float(np.abs(lhs).max()))
    ok["K1"] = w1 <= 1e-9 and w1b <= 1e-8
    print("(K1) `A_c + A_cᵀ`（÷ 大きさ）の最大 %.1e、`ĝ′ = A_c ĝ` と y の式の差（÷ 大きさ）%.1e  %s" % (w1, w1b, "当たり" if ok["K1"] else "外れ"))
    ok["K2"] = w2 <= 1e-13 and w2b <= 1e-12
    print("(K2) `K + Kᵀ` の最大 %.1e、区間の中の質量の 2 階の差分 %.1e  %s" % (w2, w2b, "当たり" if ok["K2"] else "外れ"))
    keys = [(1e3, 0.0), (1e3, 1.0 / 7.0), (1e3, 3.0 / 7.0), (1e3, 5.0 / 7.0), (1e6, 0.0), (1e6, 3.0 / 7.0)]
    many(keys)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(8) as pool:
        rad = dict(pool.imap_unordered(_rjob, [(r_, a_, ic) for r_, a_ in keys for ic in ("L", "S")], chunksize=1))
    dr, outs = 0.0, []
    for ratio, a in keys:
        for ic in ("L", "S"):
            d = float(np.linalg.norm(_RUN[(ratio, a)]["ref"][ic] - rad[(ratio, a, ic)]))
            dr = max(dr, d)
            outs.append("%g・%s・%.2f %.1e" % (ratio, ic, a, d))
    ok["K3 参照"] = dr <= 1e-8
    print("(K3 参照) 参照 − Radau：%s（最大 ＝ d_ref %.1e）  %s" % ("｜".join(outs), dr, "当たり" if ok["K3 参照"] else "外れ"))
    S6 = Sys(1e6, 3.0 / 7.0)
    w4, wh = 0.0, 0.0
    for k in range(4):
        mp = step_maps(S6, k * 0.25, (k + 1) * 0.25)
        for f, U in mp.items():
            w4 = max(w4, float(np.abs(U.T @ U - np.eye(S6.nz)).max()))
        wh = max(wh, float(np.abs(mp["MAG2H"] @ S6.vinv(k * 0.25) - S6.vinv((k + 1) * 0.25)).max()))
    ok["K4"] = w4 <= 1e-11
    print("(K4) 1 ステップの写像の `UᵀU − I` の最大 %.1e  %s" % (w4, "当たり" if ok["K4"] else "外れ"))
    wc, outs = 0.0, []
    for ratio in (1e3, 1e6):
        r = _RUN[(ratio, 3.0 / 7.0)]
        Sr = Sys(ratio, 3.0 / 7.0)
        v0, v1 = Sr.vinv(0.0, blocks=(0, 1, 2, 3)), Sr.vinv(1.0, blocks=(0, 1, 2, 3))
        for ic in ("L", "S"):
            g_0 = g0(Sr, ic)
            dd = [abs(float(v1[:, b] @ r["ref"][ic] - v0[:, b] @ g_0)) / float(np.linalg.norm(v0[:, b])) for b in range(4)]
            wc = max(wc, dd[0], dd[1])
            outs.append("%g・%s u %.1e・%.1e／v %.1e・%.1e" % (ratio, ic, dd[0], dd[1], dd[2], dd[3]))
    ok["K5"] = wc <= 1e-7 and wh <= 1e-11
    print("(K5) 参照の流れの `c_b` のずれ（÷ `|v_b|`）：%s。H：`HŨv(θ₀) − v(θ₁)` の最大 %.1e  %s" % ("｜".join(outs), wh, "当たり" if ok["K5"] else "外れ"))
    r = _RUN[(1e3, 3.0 / 7.0)]
    e_mid = float(np.linalg.norm(r[("MID", 1.0 / 16, "L")] - r["ref"]["L"]))
    e_m2 = float(np.linalg.norm(r[("MAG2", 1.0 / 16, "L")] - r["ref"]["L"]))
    ok["S1 感度"] = e_mid >= 3.0 * e_m2
    print("(S1 感度) MID の誤差 %.3e、MAG2 の誤差 %.3e（比 %.1f）  %s" % (e_mid, e_m2, e_mid / e_m2, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    b3, b6 = norms_bound(1e3), norms_bound(1e6)
    h1 = b6[0] <= 1.5 * b3[0]
    print("P1：事象の直後の区間の `‖Ω₁‖`：密度比 1e3 %.4f、1e6 %.4f（比 %.3f。線 1.5 以下）  %s" % (b3[0], b6[0], b6[0] / b3[0], "当たり" if h1 else "外れ"))
    many([(1e3, a) for a in APH])
    e = cell(1e3, "L", "MAG2", "ph")
    p1, p2 = math.log(e[0] / e[2]) / (2.0 * math.log(2.0)), math.log(e[2] / e[4]) / (2.0 * math.log(2.0))
    h2 = p1 >= 1.8 and p2 >= 1.8
    print("P2：MAG2 の誤差 %s：p₁ %.2f・p₂ %.2f（線 1.8 以上）  %s" % ("・".join("%.3e" % x for x in e), p1, p2, "当たり" if h2 else "外れ"))
    return {keys[0]: bool(h1), keys[1]: bool(h2)}


def measure_bound():
    """測るだけ（181.2 節。読み方 (あ) の (iii)）：事象の直後の区間（長さ 1/4・1/16 セル。帯の位置 1/7）の、`‖Ω₁‖`・`‖∫ S⁻¹K_ZS⁻¹‖`・`‖∫ 回る項‖`（Frobenius）と `∫‖A_c‖`。密度比 1e2・1e3・1e4・1e6。"""
    for length in (0.25, 0.0625):
        for ratio in (1e2, 1e3, 1e4, 1e6):
            b = norms_bound(ratio, length=length)
            print("区間の長さ %g・密度比 %-6g：‖Ω₁‖ %.4f｜‖∫ S⁻¹K_ZS⁻¹‖ %.4f｜‖∫ 回る項‖ %.4f｜∫‖A_c‖ %.4f" % (length, ratio, b[0], b[1], b[2], b[3]), flush=True)


def measure_tab():
    """測るだけ（181.3 節。読み方 (あ)）：形 4 つ × 密度比 1e3・1e6 × 擾乱 2 つ × 位置 2 種の、誤差（C = 1/4〜1/64）と次数。区間の数。"""
    many([(r, a) for r in (1e3, 1e6) for a in (0.0,) + APH])
    dr = 1e-8
    for ratio in (1e3, 1e6):
        for ic in ("L", "S"):
            for cls, nm in (("0", "位置 0"), ("ph", "位置 k/7 の平均")):
                print("密度比 %g・擾乱 %s・%s" % (ratio, ic, nm))
                for form in ("MID", "MAG1", "MAG2", "MAG2H"):
                    e = cell(ratio, ic, form, cls)
                    if min(e[0], e[2], e[4]) < 3.0 * dr:
                        wd = "読めない（参照）"
                    else:
                        p1, p2 = math.log(e[0] / e[2]) / (2.0 * math.log(2.0)), math.log(e[2] / e[4]) / (2.0 * math.log(2.0))
                        wd = "p₁ %.2f・p₂ %.2f%s" % (p1, p2, "" if (p1 >= 1.7 and p2 >= 1.7) else "　← 1.7 未満")
                    print("    %-6s｜誤差 %s｜%s" % (form, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), wd), flush=True)
    Sy = Sys(1e3, 3.0 / 7.0)
    print("1 ステップの区間の数（C = 1/4〜1/64。位置 3/7。密度比に依らない）：%s" % "・".join(
        "%.2f" % (sum(len(Sy.pieces(k * C, (k + 1) * C)) for k in range(int(round(1.0 / C)))) * C) for C in CS))


def measure_inv():
    """測るだけ（181.3 節。読み方 (い)）：運動量 `c_b`（u の 2 組）の、終わりの時刻でのずれ ÷ `|v_b|`（C = 1/4・1/16・1/64）。密度比 1e3・1e6、位置 3/7、擾乱 L・S。MAG2H の誤差 ÷ MAG2 の誤差も。"""
    many([(r, 3.0 / 7.0) for r in (1e3, 1e6)])
    for ratio in (1e3, 1e6):
        r = _RUN[(ratio, 3.0 / 7.0)]
        Sy = Sys(ratio, 3.0 / 7.0)
        for ic in ("L", "S"):
            g_0 = g0(Sy, ic)
            outs = []
            for form in ("MID", "MAG1", "MAG2", "MAG2H"):
                vals = []
                for C in (0.25, 1.0 / 16, 1.0 / 64):
                    g = r[(form, C, ic)]
                    vals.append("%.1e" % max(abs(float(r["v1"][:, b] @ g - r["v0"][:, b] @ g_0)) / float(np.linalg.norm(r["v0"][:, b])) for b in range(2)))
                outs.append("%s %s" % (form, "・".join(vals)))
            rr = [float(np.linalg.norm(r[("MAG2H", C, ic)] - r["ref"][ic])) / float(np.linalg.norm(r[("MAG2", C, ic)] - r["ref"][ic])) for C in (0.25, 1.0 / 16, 1.0 / 64)]
            print("密度比 %g・擾乱 %s：運動量のずれ（C = 1/4・1/16・1/64）：%s｜MAG2H の誤差 ÷ MAG2 の誤差 %s" % (ratio, ic, "｜".join(outs), "・".join("%.2f" % x for x in rr)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"bound": measure_bound, "tab": measure_tab, "inv": measure_inv}, PRED, TOOLS, __file__)
