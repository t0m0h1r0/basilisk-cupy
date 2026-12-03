"""#482 順 74・75：P1c に固有の項の抽出（非粘性・力なし）と、Y7 の配置での 1 ステップ・4 ステップ周期の線形の増幅 ―― 記録（#530）と照らす。
門つき（`_template.entry3`）。**試作のコードは、読む・呼ぶだけ（書き換えない）。既にある方式の解析で、新しい候補は出さない。未監修。**

読んだコード（本文は #518 の 36・37 節）
  `prototypes/mac_v3/grid3.py` の `S1Box.step` 410〜434 行（Y7 が使う 1 ステップ。`s1v3.py` の `step` と同じ段の列）、`project` 159〜165 行、`face_mass` 82〜90 行。
  `prototypes/mac_v3/p1b.py` の `transport_step` 17〜44 行（P1c：29 行 `ũ_b = S.solve(u, v, f, τ/2, 力)`、33〜34 行 `ũ_d = ũ_b − (τ/2)(V/m⁰) G (p_P − p_b)`、36 行 `T.step(f, ũ_d, U^h)`、40 行 `u⋆ = Tũ_d + (m⁰/m²)(u − ũ_d)`）。
  `prototypes/mac_v3/stage1.py` の `y7_run` 503〜545 行（`Grid3(n, True, True)`、帯、`U = (1, 0)`、`dt = 0.25/n`、止める条件 `_status_of` 59〜70 行：速さ > 1e6 か、セルの質量 ≤ 0）。
  `prototypes/mac_v3/eprime.py` 21〜38 行（擾乱 L・S、帯）。`prototypes/mac_v3/v5a_p1c.py` 139 行（E4 は `default_ka()` と `default_form("P1c")` の中：運ぶ値は K-A）。

式（36.1 節。非粘性・力なし・`D u = 0`）
  段の解きは射影：`𝒮(r; f) = P_f r`（`diag(m(f))` で直交）。補正の 2 段は、どの形でも `uⁿ⁺¹ = Q u⋆ + E uⁿ`（定理 38-1 の Q・E）で、R が射影なら `Q = R`、`E = 0`：`uⁿ⁺¹ = P₂ u⋆`。
  P1c：`U^h = u + (τ/2) P₀ a_T`、`ũ_b = u`、`p_b = 0`、`g := (τ/2)(V/m⁰) G p_P = (τ/2)(I − P₀) a_T`、`ũ_d = u − g`、`u⋆ = T(u − g) + (m⁰/m²) g`。
  `(m⁰/m²) g = (τ/2)(V/m²) G p_P` は、新しい質量での勾配なので `P₂` で消える。したがって
      **P1c：`uⁿ⁺¹ = P₂ T (u − g)`、素の形・P1b：`uⁿ⁺¹ = P₂ T u`。差は `−P₂ T g`、`g` = 予測の段の移流の半ステップの増分 `(τ/2) a_T` の、古い質量での勾配の部分。**
  一様な基の流れのまわりの線形化：`L_k = P_{k+1} T_k (I − (τ/2)(I − P_k) A_k)`（`A_k` は率の、一様な流れでの微分。`T_k` は、運ぶ速度を基の流れに固定した輸送）。
  Y7 は 4 ステップで帯が 1 セル進む（C = 0.25）：`F = S⁻¹ L₃ L₂ L₁ L₀`（S：1 セルのずらし）の固有値が、4 ステップあたりの増幅。y の向きは一様なので、波数 m ごとに分かれる。

2 段の実行
  1 段目 `--tools`
    (T1) 基の状態：帯が 4 ステップで 1 セル進む（`f₄` = `f₀` を 1 セルずらした物、1e-12）。一様な速度は、率が 0（≤ 1e-9）、輸送で保たれる（運ぶ速度を 1e-3 だけ乱しても、運ばれる一様な場は一様のまま：≤ 1e-10）。
    (T2) 輸送は、運ばれる場について線形（`T(a + b) − T(a) − T(b)` ≤ 1e-11。K-A・提供側とも）。率の微分の差分は、刻み 1e-6 と 1e-5 で 1e-5 以内（相対）で同じ。
    (T3) 波数ごとの小さい射影：発散 ≤ 1e-9、2 度当てても同じ、試作の `g.project`（密度比 1e3、N = 32）との差 ≤ 1e-6。
    (T4) 答えの分かっている行：式の `L_k δu` と、試作の `S1Box(form="P1c")`・`S1Box(form="plain")` の 1 ステップを実際に呼んだ差分の応答（N = 32、密度比 1e3、K-A、擾乱 L・S の型、k = 0・1）との差 ≤ 1e-4（相対、質量のノルム）。
    (S1 感度) 同じ照合で、P1c の実際の応答に「素の形の式」を当てると、差が 1e-3 以上（擾乱 L の型、k = 0）。照合が、固有の項の有無を見分ける。
    (S2 感度) 4 ステップ周期の固有値の物差し：密度比 1（単相）で、素の形・P1c とも、固有値の絶対値の最大 ≤ 1 + 1e-9（運ぶ値は提供側）。
  2 段目（引数なし）：見込みは PRED。`--scan`：波数と密度比の走査（測るだけ。長いので別の命令）。

  `--first`：線形の列の最初の数ステップと、線形の範囲の目安（測るだけ。K4・K5 の外れの後に足した。見込みは置かない）。

1 段目の実行の記録（コミット 9fa8c51。`--tools` を単独の命令で、終了の値 0。1 回で全て当たり）
    (T1) 基の状態：外れの最大 3.6e-14 ｜ (T2) 輸送の線形性・率の差分 6.9e-14 ｜ (T3) 射影：発散 1.1e-12、2 度目 8.2e-13、試作の g.project との差 8.2e-13
    (T4) 式の L_k δu と、試作の 1 ステップの差分の応答の差の最大 5.5e-05  当たり
    (S1 感度) P1c の実際の応答に、素の形の式を当てた時の差（L、k = 0）1.02  当たり ｜ (S2 感度) 密度比 1・提供側：1.000000000000  当たり
2 段目の実行の記録（コミット 9fa8c51。見込み 5 本：当たり 3〔K1・K2・K3〕、**外れ 2〔K4・K5〕**）
    (K1) 当たり。提供側・密度比 1e3：k = 0〜3 の ‖P₂TG‖ 1.76e-12・2.19e-02・1.22e-02・3.48e-02 ≤ ‖G‖ 80.4・0.548・0.310・0.266 ≤ (τ/2)‖A‖ 125.1・0.561・0.318・0.288。‖L_P1c‖ は全て 1.0000
         密度比 1e6：‖P₂TG‖ 1.04e-07・2.21e-02・1.23e-02・3.51e-02 ≤ ‖G‖ 8.04e+04・0.551・0.311・0.266 ≤ (τ/2)‖A‖ 1.25e+05・0.562・0.318・0.289。‖L_P1c‖ は全て 1.0000。‖T‖ は全て 1.000000
    (K2) 当たり：素の形（K-A）は、密度比 1e3・1e6、擾乱 L・S とも r_max 1.0000（1024 ステップ）。4 ステップ周期の固有値の最大 1.000000。
    (K3) 当たり：P1c（K-A）・密度比 1e3 は、L・S とも r_max 1.0000（r(1) = 0.173・0.993）。固有値の最大 1.000000。
    (K4) **外れ**：P1c（K-A）・密度比 1e6・L：線形の列は r(1) = 1.79e+05 で、333 ステップ目までに桁あふれ（記録は r_max 1.8e7）。4 ステップ周期の固有値の最大 68.27。
    (K5) **外れ**：同・S：r(1) = 0.9965、337 ステップ目までに 4.6e+305（記録は 16.1）。
    （記録）K-A・密度比 1e3：k = 0〜3 の ‖P₂TG‖ 0.588・2.19e-02・1.22e-02・3.55e-02、‖L_P1c‖ 1.0755・1.0000・1.0000・1.0000、‖L_素‖ 全て 1.000000、‖T‖ 全て 1.000000
    （記録）K-A・密度比 1e6：‖P₂TG‖ 588.5・2.21e-02・1.23e-02・3.58e-02、‖L_P1c‖ 588.4・1.0000・1.0000・1.0000、‖G‖ 8.04e+04・0.551・0.310・0.266
    2 本続けて外れたので、記録と大きさを合わせる読みは、ここで止めた（37 節に事実だけ）。
`--scan` の記録（コミット 9fa8c51。測るだけ。K-A、N = 64。4 ステップ周期の固有値の最大〔P1c〕｜ 1 ステップのノルムの最大〔P1c〕。素の形は、全ての組で 1.000000・1.000000）
    密度比 1e3：m = 1・2・4・8・16・24・31 → 固有値 全て 1.000000 ｜ ノルム 1.0000・1.0053・1.0755・1.1642・1.0650・1.0155・1.0077
    密度比 1e4：固有値 1.003663・1.094120・1.139644・1.512261・1.550771・1.291238・1.197340 ｜ ノルム 1.240・2.625・5.871・8.808・7.483・5.841・5.336
    密度比 1e5：固有値 1.435157・2.400564・7.186266・14.910274・16.088622・13.722713・12.837112 ｜ ノルム 8.416・25.23・58.78・88.65・75.63・59.24・54.18
    密度比 1e6：固有値 4.794761・18.672982・68.268051・148.020528・161.077325・137.720047・128.931620 ｜ ノルム 83.94・252.5・588.4・887.3・757.4・593.6・543.1
`--margin` の記録（コミット 1eb22ec。測るだけ。余裕の診断〔#145 の F 7366996949〕の見込みの材料。見込みの表は #482 の D 7367123725。クーラン数を引数にした後の `--tools` は、元のまま全て当たり）
    （照合）C = 0.5・N = 32・密度比 1e3・擾乱 L・k = 0：式の L₀δu と、試作の 1 ステップの差分の応答の差 1.8e-04
    密度比 2e3・C = 0.25：周期ごとの固有値の最大（m = 1・2・4・8・16・24・31）1.000000・1.000000・1.002666・1.000000・1.000000・1.000000・1.000000 ｜ 1 ステップのノルムの最大 1.000・1.067・1.404・1.846・1.574・1.291・1.214
        L：r(1) 6.2855e-01、r_max 1.0000（ステップ 0）、r(1024) 4.225e-02、max|δU^h| 4.62e-04 ｜ S：9.9309e-01、1.0000、2.659e-02、6.81e-05
    密度比 3e3・C = 0.25：固有値 1.000000・1.000000・1.022026・1.010483・1.000000・1.000000・1.000000 ｜ ノルム 1.007・1.176・1.888・2.673・2.264・1.792・1.652
        L：r(1) 1.4436、r_max 3.9907e+03（ステップ 1021）、r(1024) 3.594e+03、max|δU^h| 6.95e-04 ｜ S：9.9310e-01、1.8849e+01（1021）、1.698e+01、1.02e-04
    密度比 5e3・C = 0.25：固有値 1.000000・1.021515・1.062656・1.035072・1.000000・1.000000・1.000000
        L：r(1) 4.1509、r_max 6.4758e+12（1021）、r(1024) 5.497e+12、max|δU^h| 1.16e-03 ｜ S：9.9310e-01、5.0753e+09（1021）、4.308e+09、1.71e-04
    密度比 1e3・C = 0.5（2 ステップ周期）：固有値 1.000000・1.006368・1.034219・1.020121・1.000000・1.000000・1.000000 ｜ ノルム 1.010・1.169・1.734・2.441・2.100・1.665・1.536
        L：r(1) 6.6213e-01、r_max 1.0851e+14（1023）、r(1024) 1.012e+14、max|δU^h| 4.63e-04 ｜ S：9.9081e-01、5.8341e+11（1023）、5.442e+11、6.81e-05
`--first` の記録（コミット 8b80c0e。測るだけ。K-A、N = 64、m = 4。線形の列 r(1)・r(4)・r(8)）
    密度比 1e3：L 1.7324e-01・3.0934e-02・2.7496e-03 ｜ S 9.9309e-01・9.7073e-01・9.4875e-01 ｜ (τ/2)‖A₀‖ 1.2506e+02 ｜ 目安 3.20e-05
    密度比 1e4：L 1.7202e+01・4.6657e+00・5.4386e-01 ｜ S 9.9312e-01・9.7074e-01・9.4878e-01 ｜ 1.2501e+03 ｜ 3.20e-07
    密度比 1e5：L 1.7867e+03・5.2384e+02・2.0172e+04 ｜ S 9.9343e-01・9.7084e-01・9.5127e-01 ｜ 1.2500e+04 ｜ 3.20e-09
    密度比 1e6：L 1.7940e+05・5.2998e+04・2.3926e+08 ｜ S 9.9651e-01・9.7175e-01・5.3572e+00 ｜ 1.2500e+05 ｜ 3.20e-11
    擾乱の速度の最大：L 2.55e-06、S 9.74e-07
    提供側の P1c（密度比 1e3・1e6、m = 4・16）：4 ステップ周期の固有値の最大 1.000000000、1 ステップのノルムの最大 1.000000000（素の形も 1.000000000）
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from _template import entry3  # noqa: E402

PRED = {
    "K1 上界（提供側の輸送）：固有の項のノルムは、勾配の部分 g のノルム以下": {
        "線": "N = 64、m = 4、運ぶ値は提供側、密度比 1e3・1e6、k = 0〜3 の 8 組の全てで：`‖P₂ T G_k‖_{M⁰→M²} ≤ ‖G_k‖_{M⁰} (1 + 1e-9)`、`‖G_k‖_{M⁰} ≤ (τ/2)‖A_k‖_{M⁰} (1 + 1e-9)`（`G_k = (τ/2)(I − P_k)A_k`）",
        "見積もり": "提供側の輸送は `M⁰ → M²` で非拡大（15.2 節の補題 B）、射影は非拡大（補題 A）、`I − P₀` は `M⁰` で直交の射影",
        "感度": "S2 感度",
        "時刻": "該当しない：1 ステップの作用素のノルム",
    },
    "K2 素の形（K-A）は、Y7 の配置で増幅しない": {
        "線": "N = 64、K-A、密度比 1e3・1e6、m = 4：擾乱 L・S から 1024 ステップの線形の列で、`r_max`（`E′` の比の最大）≤ 1 + 1e-3",
        "見積もり": "記録：K0 の K-A（素の形）の同じ 2 本は `r_max` 1.0（#319 の A 7363656764 が引くノート 162 の 2b 節。C・E の OK は #530）",
        "感度": "S2 感度",
        "時刻": "記録と同じ：毎ステップの `E′` の比の最大（1024 ステップ）。帯は 4 ステップごとに格子に対して同じ位置",
    },
    "K3 P1c（K-A）・密度比 1e3 は、増幅しない": {
        "線": "N = 64、K-A、密度比 1e3、m = 4：擾乱 L・S から 1024 ステップの線形の列で `r_max` ≤ 1 + 1e-3",
        "見積もり": "記録（#530、#319 の A 7363656764）：密度比 1e3 の 2 本は `r_max` 1.0、1024 ステップ",
        "感度": "S1 感度",
        "時刻": "記録と同じ",
    },
    "K4 P1c（K-A）・密度比 1e6・擾乱 L：線形の列が、記録の増幅を桁で再現する": {
        "線": "N = 64、K-A、密度比 1e6、m = 4、擾乱 L：339 ステップまでの線形の列の `r_max` が [1.8e6, 1.8e8]（記録 1.8e7 の 10 倍以内）",
        "見積もり": "見立て：密度比 1e6 の増幅は、固有の項 `−P₂ T g` の線形の機構（一様な基の流れのまわり。質量の擾乱は速度に戻らない）。記録：`r_max` 1.8e7（t = 1.27）",
        "感度": "S1 感度",
        "時刻": "記録の `r_max` は 339 ステップ目までの最大（t = 1.27 は 325 ステップ目）。線形の列も 339 ステップまでの最大で比べる",
    },
    "K5 同・擾乱 S：線形の列の増幅は、記録の 16.1 の 10 倍以内": {
        "線": "N = 64、K-A、密度比 1e6、m = 4、擾乱 S：339 ステップまでの線形の列の `r_max` が [1.61, 161]",
        "見積もり": "同じ見立て。記録：`r_max` 16.1",
        "感度": "S1 感度",
        "時刻": "K4 と同じ",
    },
}


# ---------------------------------------------------------------------------------------------------------------------
class Mode:
    """Y7 の型の配置（帯 [n/8, 3n/8)、U = (1, 0)、dt = 0.25 h）での、y の波数 m の成分の上の作用素。試作の関数を呼んで作る。"""

    def __init__(self, n, ratio, m, carry="KA", C=0.25):
        from prototypes.mac_v3.grid3 import Grid3, Transport3Box
        self.n, self.m, self.ratio, self.carry = n, m, ratio, carry
        self.g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
        self.T = Transport3Box(self.g, carry=carry)
        self.C, self.ncyc = C, int(round(1.0 / C))      # 帯が 1 セル進むステップの数（C = 0.25 で 4。余裕の診断〔12-03〕で C = 0.5 を足した）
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

    # --- 波数 m の成分の座標：z = [uc, us, vc, vs]（各 n）---
    def fields(self, z):
        n = self.n
        uc, us, vc, vs = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n:]
        return (uc[:, None] * self.c[None, :] + us[:, None] * self.s[None, :],
                vc[:, None] * self.c[None, :] + vs[:, None] * self.s[None, :])

    def coords(self, u, v):
        n = self.n
        k = 2.0 / n
        return np.concatenate([k * (u @ self.c), k * (u @ self.s), k * (v @ self.c), k * (v @ self.s)])

    def cell_fields(self, q):
        n = self.n
        return q[:n, None] * self.c[None, :] + q[n:, None] * self.s[None, :]

    def cell_coords(self, p):
        k = 2.0 / self.n
        return np.concatenate([k * (p @ self.c), k * (p @ self.s)])

    def mass(self, k):
        mu, mv = self.g.face_mass(self.f[k])
        return np.concatenate([mu[:, 0], mu[:, 0], mv[:, 0], mv[:, 0]])

    def DG(self):
        if self._D is None:
            n = self.n
            D = np.zeros((2 * n, 4 * n))
            for j in range(4 * n):
                e = np.zeros(4 * n)
                e[j] = 1.0
                D[:, j] = self.cell_coords(self.g.div(*self.fields(e)))
            G = np.zeros((4 * n, 2 * n))
            for j in range(2 * n):
                e = np.zeros(2 * n)
                e[j] = 1.0
                G[:, j] = self.coords(*self.g.grad(self.cell_fields(e)))
            self._D, self._G = D, G
        return self._D, self._G

    def P(self, k):
        D, G = self.DG()
        c = self.g.V / self.mass(k)
        L = D @ (c[:, None] * G)
        return np.eye(4 * self.n) - (c[:, None] * G) @ np.linalg.pinv(L, rcond=1e-13) @ D

    def A(self, k, eps=1e-6):
        from prototypes.mac_v3.grid3 import advect_rate3
        n = self.n
        one, zero = np.ones((n, n)), np.zeros((n, n))
        out = np.zeros((4 * n, 4 * n))
        for j in range(4 * n):
            e = np.zeros(4 * n)
            e[j] = 1.0
            du, dv = self.fields(e)
            ap = advect_rate3(self.g, self.f[k], one + eps * du, zero + eps * dv, carry=self.carry)
            am = advect_rate3(self.g, self.f[k], one - eps * du, zero - eps * dv, carry=self.carry)
            out[:, j] = self.coords((ap[0] - am[0]) / (2 * eps), (ap[1] - am[1]) / (2 * eps))
        return out

    def Tm(self, k):
        n = self.n
        one, zero = np.ones((n, n)), np.zeros((n, n))
        out = np.zeros((4 * n, 4 * n))
        for j in range(4 * n):
            e = np.zeros(4 * n)
            e[j] = 1.0
            du, dv = self.fields(e)
            _, tu, tv = self.T.step(self.f[k], du, dv, one.copy(), zero.copy(), self.dt)
            out[:, j] = self.coords(tu, tv)
        return out

    def shift_back(self):
        """S⁻¹：場を 1 セルだけ x の負の向きにずらす（f₄ の配置を f₀ の配置に戻す）。"""
        n = self.n
        S = np.zeros((4 * n, 4 * n))
        for b in range(4):
            for i in range(n):
                S[b * n + i, b * n + (i + 1) % n] = 1.0
        return S

    def build(self):
        nc = self.ncyc
        Ps = [self.P(k) for k in range(nc)]
        Ps.append(None)
        Lp, Lc, parts = [], [], []
        Sb = self.shift_back()
        for k in range(nc):
            P0 = Ps[k]
            P2 = Ps[k + 1] if k < nc - 1 else Sb.T @ Ps[0] @ Sb     # 周期の終わりの配置 = f₀ を 1 セル進めた物
            Ak, Tk = self.A(k), self.Tm(k)
            Gk = 0.5 * self.dt * (np.eye(self.nz) - P0) @ Ak
            Lp.append(P2 @ Tk)
            Lc.append(P2 @ Tk @ (np.eye(self.nz) - Gk))
            parts.append((P0, P2, Ak, Tk, Gk))
        self.Lp, self.Lc, self.parts, self.Sb = Lp, Lc, parts, Sb
        return self

    def wnorm(self, B, k_in, k_out):
        """‖B‖（入力は M(f_k_in)、出力は M(f_k_out) のノルム）。k = 4 は f₀ を 1 セル進めた配置。"""
        def w(k):
            if k == self.ncyc:
                return self.Sb.T @ self.mass(0)
            return self.mass(k)
        return float(np.linalg.norm(np.sqrt(w(k_out))[:, None] * B / np.sqrt(w(k_in))[None, :], 2))

    def floquet(self, form):
        Ls = self.Lc if form == "P1c" else self.Lp
        F = np.eye(self.nz)
        for k in range(self.ncyc):
            F = Ls[k] @ F
        return float(np.abs(np.linalg.eigvals(self.Sb @ F)).max())

    def y7_init(self, ic, eps=1e-6, mx=4):
        """`eprime.y7_fields` の擾乱（一様な流れを引いた物）を、この配置（N、帯）に移した物。L：帯の前の縁の 1 つ先の節の列。"""
        n, m = self.n, self.m
        h = 1.0 / n
        I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        if ic == "L":
            psi = np.where(I == 3 * n // 8 + 1, 1.0, 0.0) * np.cos(2 * math.pi * m * J / n) * eps / (2 * math.pi * m)
        else:
            psi = np.cos(2 * math.pi * mx * I / n) * np.cos(2 * math.pi * m * J / n) * eps / (2 * math.pi * m)
        return (np.roll(psi, -1, 1) - psi) / h, -(np.roll(psi, -1, 0) - psi) / h

    def march(self, form, ic, steps):
        """線形の列。戻り値：r（`E′` の比、毎ステップ。質量は基の流れの物）。"""
        Ls = self.Lc if form == "P1c" else self.Lp
        z = self.coords(*self.y7_init(ic))
        nc = self.ncyc
        ms = [self.mass(k) for k in range(nc)]
        e0 = float((ms[0] * z * z).sum())
        r = [1.0]
        for s_ in range(steps):
            k = s_ % nc
            z = Ls[k] @ z
            if k == nc - 1:
                z = self.Sb @ z
            r.append(float((ms[(k + 1) % nc] * z * z).sum()) / e0)
        return np.array(r)


def actual_response(md, form, k, du, dv, eps, tol=1e-12):
    """試作の `S1Box.step` を実際に呼んだ、一様な流れのまわりの差分の応答（速度）。"""
    from prototypes.mac_v3.grid3 import S1Box
    n = md.n
    one, zero = np.ones((n, n)), np.zeros((n, n))
    out = []
    for sg in (1.0, -1.0):
        I = S1Box(md.g, tol=tol, uref=1.0, carry=md.carry, form=form)
        _, U2, V2 = I.step(md.f[k].copy(), one + sg * eps * du, zero + sg * eps * dv, 0.0, md.dt)
        out.append((U2, V2))
    return (out[0][0] - out[1][0]) / (2 * eps), (out[0][1] - out[1][1]) / (2 * eps)


def rel_m(md, k, a, b):
    w = md.mass(k if k < 4 else 0)
    if k == 4:
        w = md.Sb.T @ w
    return math.sqrt(float((w * (a - b) ** 2).sum()) / max(float((w * b * b).sum()), 1e-300))


# ---------------------------------------------------------------------------------------------------------------------
def tools():
    ok = {}
    # (T1)(T2)
    w1 = w2 = 0.0
    for carry in ("KA", "donor"):
        md = Mode(32, 1e3, 2, carry)
        n = md.n
        w1 = max(w1, float(np.abs(md.f[md.ncyc] - np.roll(md.f[0], 1, 0)).max()))
        from prototypes.mac_v3.grid3 import advect_rate3
        one, zero = np.ones((n, n)), np.zeros((n, n))
        rng = np.random.default_rng(5)
        for k in range(4):
            a = advect_rate3(md.g, md.f[k], one, zero, carry=carry)
            w1 = max(w1, float(max(np.abs(a[0]).max(), np.abs(a[1]).max())))
            cu, cv = one + 1e-3 * rng.standard_normal((n, n)), 1e-3 * rng.standard_normal((n, n))
            _, tu, tv = md.T.step(md.f[k], one.copy(), zero.copy(), cu, cv, md.dt)
            w1 = max(w1, float(max(np.abs(tu - 1.0).max(), np.abs(tv).max())))
            a_, b_ = rng.standard_normal((2, n, n)), rng.standard_normal((2, n, n))
            ta = md.T.step(md.f[k], a_[0], a_[1], one.copy(), zero.copy(), md.dt)
            tb = md.T.step(md.f[k], b_[0], b_[1], one.copy(), zero.copy(), md.dt)
            tab = md.T.step(md.f[k], a_[0] + b_[0], a_[1] + b_[1], one.copy(), zero.copy(), md.dt)
            w2 = max(w2, float(np.abs(tab[1] - ta[1] - tb[1]).max()), float(np.abs(tab[2] - ta[2] - tb[2]).max()))
        A6, A5 = md.A(0, 1e-6), md.A(0, 1e-5)
        w2 = max(w2, float(np.abs(A6 - A5).max() / max(np.abs(A6).max(), 1e-300)) * 1e-6)   # 相対 1e-5 を、線 1e-11 の尺度に
    ok["T1"] = w1 <= 1e-9
    ok["T2"] = w2 <= 1e-11
    print("(T1) 基の状態（4 ステップで 1 セル・一様な速度の率 0・輸送で保つ）：外れの最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    print("(T2) 輸送の線形性・率の差分の刻みへの依り方（尺度を合わせた最大）%.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    # (T3)
    md = Mode(32, 1e3, 2, "KA").build()
    rng = np.random.default_rng(7)
    z = rng.standard_normal(md.nz)
    P1 = md.P(1)
    D, _ = md.DG()
    d1 = float(np.abs(D @ (P1 @ z)).max()) / 32
    d2 = float(np.abs(P1 @ (P1 @ z) - P1 @ z).max())
    u, v = md.fields(z)
    pu, pv, _ = md.g.project(u.copy(), v.copy(), md.f[1], 1e-12)
    d3 = float(np.abs(md.coords(pu, pv) - P1 @ z).max())
    ok["T3"] = d1 <= 1e-9 and d2 <= 1e-9 and d3 <= 1e-6
    print("(T3) 波数ごとの射影：発散 %.1e、2 度目との差 %.1e、試作の g.project との差 %.1e  %s" % (d1, d2, d3, "当たり" if ok["T3"] else "外れ"))
    # (T4)(S1)
    w4, s1 = 0.0, None
    for ic in ("L", "S"):
        du, dv = md.y7_init(ic, eps=1.0)
        z0 = md.coords(du, dv)
        for k in (0, 1):
            for form, Ls in (("P1c", md.Lc), ("plain", md.Lp)):
                au, av = actual_response(md, form, k, du, dv, 1e-5)
                za = md.coords(au, av)
                w4 = max(w4, rel_m(md, k + 1, Ls[k] @ z0, za))
                if form == "P1c" and ic == "L" and k == 0:
                    s1 = rel_m(md, k + 1, md.Lp[k] @ z0, za)
    ok["T4"] = w4 <= 1e-4
    print("(T4) 式の L_k δu と、試作の 1 ステップの差分の応答（N = 32、密度比 1e3、K-A、L・S、k = 0・1、P1c・素の形）の差の最大 %.1e  %s" % (w4, "当たり" if ok["T4"] else "外れ"))
    ok["S1 感度"] = s1 is not None and s1 >= 1e-3
    print("(S1 感度) P1c の実際の応答に、素の形の式を当てた時の差（L、k = 0）%.2e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    # (S2)
    m1 = Mode(32, 1.0, 2, "donor").build()
    fl = max(m1.floquet("P1c"), m1.floquet("plain"))
    ok["S2 感度"] = fl <= 1.0 + 1e-9
    print("(S2 感度) 密度比 1・提供側：4 ステップ周期の固有値の絶対値の最大（P1c・素の形の大きい方）%.12f  %s" % (fl, "当たり" if ok["S2 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    if "--scan" in sys.argv:
        return main_scan()
    if "--first" in sys.argv:
        return main_first()
    if "--margin" in sys.argv:
        return main_margin()
    # K1
    good = True
    for ratio in (1e3, 1e6):
        md = Mode(64, ratio, 4, "donor").build()
        for k in range(4):
            P0, P2, Ak, Tk, Gk = md.parts[k]
            a = md.wnorm(P2 @ Tk @ Gk, k, k + 1)
            b = md.wnorm(Gk, k, k)
            c = 0.5 * md.dt * md.wnorm(Ak, k, k)
            t = md.wnorm(Tk, k, k + 1)
            hit = a <= b * (1 + 1e-9) and b <= c * (1 + 1e-9)
            good &= hit
            print("    K1 提供側・密度比 %g・k = %d：‖P₂TG‖ %.4e ≤ ‖G‖ %.4e ≤ (τ/2)‖A‖ %.4e ｜ ‖T‖ %.6f ｜ ‖L_P1c‖ %.4e ｜ ‖L_素‖ %.6f  %s"
                  % (ratio, k, a, b, c, t, md.wnorm(md.Lc[k], k, k + 1), md.wnorm(md.Lp[k], k, k + 1), "○" if hit else "×"))
    print("(K1)  %s" % ("当たり" if good else "外れ"))
    # K2〜K5
    res = {}
    for ratio in (1e3, 1e6):
        md = Mode(64, ratio, 4, "KA").build()
        for form in ("plain", "P1c"):
            for ic in ("L", "S"):
                r = md.march(form, ic, 1024)
                res[(ratio, form, ic)] = r
                print("    密度比 %g・%s・擾乱 %s（K-A、m = 4）：r_max（339 ステップまで）%.4e〔ステップ %d〕｜ r_max（1024 まで）%.4e〔ステップ %d〕｜ r(1) %.4e ｜ 4 ステップ周期の固有値の最大 %.6f"
                      % (ratio, form, ic, r[:340].max(), int(np.argmax(r[:340])), r.max(), int(np.argmax(r)), r[1], md.floquet(form)))
        for k in range(4):
            P0, P2, Ak, Tk, Gk = md.parts[k]
            print("        （記録）密度比 %g・K-A・k = %d：‖T‖ %.6f ｜ ‖G‖ %.4e ｜ ‖P₂TG‖ %.4e ｜ ‖L_P1c‖ %.4e ｜ ‖L_素‖ %.6f"
                  % (ratio, k, md.wnorm(Tk, k, k + 1), md.wnorm(Gk, k, k), md.wnorm(P2 @ Tk @ Gk, k, k + 1), md.wnorm(md.Lc[k], k, k + 1), md.wnorm(md.Lp[k], k, k + 1)))
    k2 = all(res[(ra, "plain", ic)].max() <= 1 + 1e-3 for ra in (1e3, 1e6) for ic in ("L", "S"))
    k3 = all(res[(1e3, "P1c", ic)].max() <= 1 + 1e-3 for ic in ("L", "S"))
    k4 = 1.8e6 <= res[(1e6, "P1c", "L")][:340].max() <= 1.8e8
    k5 = 1.61 <= res[(1e6, "P1c", "S")][:340].max() <= 161.0
    for nm, v in (("K2", k2), ("K3", k3), ("K4", k4), ("K5", k5)):
        print("(%s)  %s" % (nm, "当たり" if v else "外れ"))


def main_first():
    """測るだけ：線形の列の最初の数ステップ（擾乱 L・S、K-A、m = 4）と、線形の範囲の目安、提供側の P1c の 4 ステップ周期の固有値。"""
    for ratio in (1e3, 1e4, 1e5, 1e6):
        md = Mode(64, ratio, 4, "KA").build()
        a0 = 0.5 * md.dt * md.wnorm(md.parts[0][2], 0, 0)
        for ic in ("L", "S"):
            r = md.march("P1c", ic, 8)
            du, dv = md.y7_init(ic)
            print("    密度比 %g・擾乱 %s：線形の列 r(1) %.4e ｜ r(4) %.4e ｜ r(8) %.4e ｜ 擾乱の速度の最大 %.2e ｜ (τ/2)‖A₀‖ %.4e ｜ 目安 1/((τ/2)‖A₀‖ C r) %.2e"
                  % (ratio, ic, r[1], r[4], r[8], float(max(np.abs(du).max(), np.abs(dv).max())), a0, 1.0 / (a0 * 0.25 * ratio)), flush=True)
    for ratio in (1e3, 1e6):
        for m in (4, 16):
            md = Mode(64, ratio, m, "donor").build()
            print("    提供側・密度比 %g・m = %d：4 ステップ周期の固有値の最大 P1c %.9f・素 %.9f ｜ 1 ステップのノルムの最大 P1c %.9f"
                  % (ratio, m, md.floquet("P1c"), md.floquet("plain"), max(md.wnorm(md.Lc[k], k, k + 1) for k in range(4))), flush=True)


def main_margin():
    """測るだけ（#145 の F 7366996949 の「余裕の診断」の見込みの材料）：P1c・K-A、N = 64、Y7。密度比 2e3・3e3・5e3（C = 0.25）と、密度比 1e3・C = 0.5。
    線形の列（m = 4、擾乱 L・S、1024 ステップ）の r(1)・r_max、周期ごとの固有値の最大（m の走査）、最初のステップの予測の速度の擾乱の最大。"""
    md = Mode(32, 1e3, 2, "KA", C=0.5).build()
    du, dv = md.y7_init("L", eps=1.0)
    au, av = actual_response(md, "P1c", 0, du, dv, 1e-5)
    print("    （照合）C = 0.5・N = 32・密度比 1e3・擾乱 L・k = 0：式の L₀δu と、試作の 1 ステップの差分の応答の差 %.1e" % rel_m(md, 1, md.Lc[0] @ md.coords(du, dv), md.coords(au, av)), flush=True)
    for ratio, C in ((2e3, 0.25), (3e3, 0.25), (5e3, 0.25), (1e3, 0.5)):
        fl = {}
        for m in (1, 2, 4, 8, 16, 24, 31):
            mm = Mode(64, ratio, m, "KA", C=C).build()
            fl[m] = (mm.floquet("P1c"), max(mm.wnorm(mm.Lc[k], k, k + 1) for k in range(mm.ncyc)))
            if m == 4:
                md4 = mm
        print("    密度比 %g・C = %g：周期ごとの固有値の最大（m = 1・2・4・8・16・24・31）%s ｜ 1 ステップのノルムの最大 %s"
              % (ratio, C, "・".join("%.6f" % fl[m][0] for m in sorted(fl)), "・".join("%.3f" % fl[m][1] for m in sorted(fl))), flush=True)
        P0, P2, Ak, Tk, Gk = md4.parts[0]
        for ic in ("L", "S"):
            r = md4.march("P1c", ic, 1024)
            z0 = md4.coords(*md4.y7_init(ic))
            zU = z0 + 0.5 * md4.dt * (P0 @ (Ak @ z0))
            print("        擾乱 %s：線形の列 r(1) %.4e ｜ r_max（1024 まで）%.4e〔ステップ %d〕｜ r(1024) %.3e ｜ 最初のステップの max|δU^h| %.2e"
                  % (ic, r[1], r.max(), int(np.argmax(r)), r[-1], float(max(np.abs(f_).max() for f_ in md4.fields(zU)))), flush=True)


def main_scan():
    """測るだけ：波数 m と密度比の走査（K-A。4 ステップ周期の固有値の絶対値の最大、1 ステップのノルムの最大）。"""
    for ratio in (1e3, 1e4, 1e5, 1e6):
        for m in (1, 2, 4, 8, 16, 24, 31):
            md = Mode(64, ratio, m, "KA").build()
            n1 = max(md.wnorm(md.Lc[k], k, k + 1) for k in range(4))
            n0 = max(md.wnorm(md.Lp[k], k, k + 1) for k in range(4))
            print("    密度比 %g・m = %2d：4 ステップ周期の固有値の最大 P1c %.6f・素 %.6f ｜ 1 ステップのノルムの最大 P1c %.4e・素 %.6f"
                  % (ratio, m, md.floquet("P1c"), md.floquet("plain"), n1, n0), flush=True)


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
