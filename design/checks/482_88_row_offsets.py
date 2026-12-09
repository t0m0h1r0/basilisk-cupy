"""#482 自選 順 88：行ごとに先・後へずれた基の状態での、1 周期の写像の固有値と冪のノルム（N = 32、2 次元の全体：2048 次元）。門つき（`_template.entry5`）。
**試作のコードは、読む・呼ぶだけ（`Grid3`・`Transport3Box`・`advect_rate3`）。新しい方式の候補は出さない。未監修。**
読んだコード：39.0・42.0 節の表と同じ（新しい関数は読んでいない）。式：36 節の `L_k = P_{k+1}T_k(I − (τ/2)(I − P_k)A_k)` を、y の波数に分けずに組む。周期の写像 `F = S⁻¹L₃L₂L₁L₀`。
基の状態（Y7 の型、N = 32：帯 [4, 12)、C = 0.25、K-A）：
  "sync"：同期（縁が面の上）。"behind"：全ての行で、縁の列が f = 1 − ε。"ahead"：全ての行で、縁の先の列に f = ε。
  "rows"：行 j で `cos(2π m j/N) > 0`（m = 2）なら先へ、そうでなければ後へ（擾乱の波数と同じ型の、行ごとのずれ）。
どれも、一様な並進では 4 ステップで 1 セル進む周期の配置（道具の行 T2）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：同期した基の状態で、2 次元の全体の周期の固有値の最大が、波数ごとの値（`Mode(32, 1e4, m)`、m = 1〜15）の最大と 1e-4 で同じ。
    (T2) 4 つの基の状態が周期である事（4 ステップ後 = 1 セルずらした f₀：1e-12）。
    (S1 感度) "behind"（全ての行が後へ）では、固有値の最大 ≤ 1 + 1e-6、周期の写像のノルム ≤ 1 + 1e-6（46.3 節：ノルム 1.000）。同期では固有値の最大 ≥ 1.05：物差しが見分ける。
  `--read`：見込みは PRED。

実行の記録
  `--tools` 1 回目（コミット 9febac2）：(T1) 同期：2 次元の全体 1.651393、波数ごとの最大 1.651393  当たり ｜ **(T2) 外れ（周期からの外れ 2.7e-10）** ｜ (S1 感度) 全ての行が後へ：1.000000・1.000000  当たり
    切り分け：外れは "rows" だけ（sync・behind は 0、ahead は 6.1e-17）。"rows" は、ずれの向きが替わる行の境の 8 セルで 2.7e-10（ε の 3 %）違い、2 セルで、混ざった・純の区別が替わる：
    行ごとにずれた配置は、厳密には周期の配置でない（境の行で、PLIC の線が y の向きの成分を持ち、体積率が少し移る）。**読む行は流していない。**
  〔直し（読む行を流す前）〕"rows" は、周期の写像の冪 `Fⁿ` ではなく、**実際に進む基の状態に沿った 4n ステップの積 `Π_n`** で読む（格子の上を進む帯をそのまま追う。ずらし戻しは使わない）。
    道具の行 T2 は「sync・behind・ahead が周期（1e-12）」と「同期では、1 周期の積のノルムが `‖F‖` と 1e-8 で同じ」に替えた。線の数（30）と見立ては同じ。**読む長さは 8 周期から 4 周期に縮めた**（1 ステップごとに
    輸送・率・射影の行列を作り直すので、8 周期は 10 分に収まらない。記録の `r_max` は 17 ステップ目＝約 4 周期。線は、厳しくなる側）。
  `--tools` 2 回目（コミット 68e5781）：(T1) 1.651393・1.651393 ｜ (T2) 周期からの外れ 6.1e-17（rows は 2.7e-10）。同期の 1 周期の積のノルム 4.284591、‖F‖ 4.284591 ｜ (S1 感度) 1.000000・1.000000（同期の固有値 1.651393）  全て当たり
  `--read`（コミット 68e5781。見込み 1 本：**外れ**）：rows の 1〜4 周期の積のノルム 2.3067・1.5170・1.3782・1.3713（線は「最大が 30 以上」）
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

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


N, RATIO, C, EPS, MW = 32, 1e4, 0.25, 1e-8, 2

TOOLS = {
    "T1": {"長さ": "該当しない：周期の積の固有値"},
    "T2": {"長さ": "4 ステップ（1 周期）：周期の確かめと、1 周期の積の照合"},
    "S1 感度": {"長さ": "該当しない：周期の積の固有値とノルム"},
}

PRED = {
    "M3 行ごとにずれた基の状態で、周期の写像の冪のノルムが、記録の増幅の桁まで育つ": {
        "線": "N = 32、密度比 1e4、K-A、P1c、基の状態 \"rows\"（ε = 1e-8、m = 2）：実際に進む基の状態に沿った 4n ステップの積 `Π_n` のノルム（入力は始めの質量、出力は終わりの質量）の `max_{n ≤ 4}` ≥ 30（エネルギーで 900 倍以上）〔流す前の直し：`Fⁿ`・n ≤ 8 から。理由は頭の注〕",
        "見積もり": "見立て：縁が面を通るステップごとの過渡の増幅（1 ステップのノルム 4.1：46.3 節の「先へ」の値）が、周期ごとに重なる。#536 の密度比 1e4・擾乱 L：`r` は 8 ステップ目の 13.6 から 17 ステップ目の 1.34e4（約 1e3 倍、振幅で約 30 倍）。重ならなければ、冪のノルムは 4〜6 のまま：外れうる",
        "感度": "S1 感度",
        "時刻": "周期の終わり（縁が、ずれ ε を除いて面の上に在る時刻）ごとのノルム。4 周期 = 16 ステップ：記録の `r_max` は 17 ステップ目（約 4 周期）",
        "退化": "ノルムが有限でなければ外れ",
    },
}


class Full:
    def __init__(self, kind, n=N, ratio=RATIO, eps=EPS):
        from prototypes.mac_v3.grid3 import Grid3, Transport3Box
        self.n, self.kind = n, kind
        self.g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
        self.T = Transport3Box(self.g, carry="KA")
        self.dt = C / n
        f = np.zeros((n, n))
        f[n // 8: 3 * n // 8, :] = 1.0
        ie = 3 * n // 8
        if kind == "behind":
            f[ie - 1, :] = 1.0 - eps
        elif kind == "ahead":
            f[ie, :] = eps
        elif kind == "rows":
            up = np.cos(2 * math.pi * MW * np.arange(n) / n) > 0
            f[ie, up] = eps
            f[ie - 1, ~up] = 1.0 - eps
        one, zero = np.ones((n, n)), np.zeros((n, n))
        self.f = [f]
        for _ in range(4):
            f1, _, _ = self.T.step(self.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), self.dt)
            self.f.append(np.asarray(f1, float))
        self.nu = n * n
        self.nz = 2 * n * n

    def vec(self, u, v):
        return np.concatenate([np.asarray(u, float).ravel(), np.asarray(v, float).ravel()])

    def fields(self, z):
        n = self.n
        return z[:self.nu].reshape(n, n), z[self.nu:].reshape(n, n)

    def mass(self, k):
        mu, mv = self.g.face_mass(self.f[k])
        return self.vec(mu, mv)

    def build(self):
        from prototypes.mac_v3.grid3 import advect_rate3
        n, g = self.n, self.g
        nz, nc = self.nz, n * n
        D = np.zeros((nc, nz))
        G = np.zeros((nz, nc))
        for j in range(nz):
            e = np.zeros(nz)
            e[j] = 1.0
            D[:, j] = g.div(*self.fields(e)).ravel()
        for j in range(nc):
            e = np.zeros(nc)
            e[j] = 1.0
            G[:, j] = self.vec(*g.grad(e.reshape(n, n)))
        one, zero = np.ones((n, n)), np.zeros((n, n))
        I = np.eye(nz)

        def P(k):
            c = g.V / self.mass(k)
            CG = c[:, None] * G
            return I - CG @ np.linalg.pinv(D @ CG, rcond=1e-12) @ D
        Ps = [P(k) for k in range(4)]
        S = np.zeros((nz, nz))                                   # 1 セルだけ x の負の向きへ戻す
        idx = np.arange(n * n).reshape(n, n)
        back = np.roll(idx, -1, 0).ravel()
        S[np.arange(n * n), back] = 1.0
        S[n * n + np.arange(n * n), n * n + back] = 1.0
        self.S = S
        F = I.copy()
        eps_fd = 1e-6
        for k in range(4):
            Tk = np.zeros((nz, nz))
            Ak = np.zeros((nz, nz))
            for j in range(nz):
                e = np.zeros(nz)
                e[j] = 1.0
                du, dv = self.fields(e)
                _, tu, tv = self.T.step(self.f[k], du.copy(), dv.copy(), one.copy(), zero.copy(), self.dt)
                Tk[:, j] = self.vec(tu, tv)
                ap = advect_rate3(g, self.f[k], one + eps_fd * du, zero + eps_fd * dv, carry="KA")
                am = advect_rate3(g, self.f[k], one - eps_fd * du, zero - eps_fd * dv, carry="KA")
                Ak[:, j] = self.vec((ap[0] - am[0]) / (2 * eps_fd), (ap[1] - am[1]) / (2 * eps_fd))
            P2 = Ps[k + 1] if k < 3 else S.T @ Ps[0] @ S
            F = (P2 @ Tk @ (I - 0.5 * self.dt * (I - Ps[k]) @ Ak)) @ F
        self.F = S @ F
        return self

    def rho(self):
        return float(np.abs(np.linalg.eigvals(self.F)).max())

    def power_norms(self, nmax=8):
        w = np.sqrt(self.mass(0))
        B = w[:, None] * self.F / w[None, :]
        out, Pw = [], np.eye(self.nz)
        for _ in range(nmax):
            Pw = B @ Pw
            out.append(float(np.linalg.norm(Pw, 2)))
        return out


def chain_norms(kind, ncyc, n=N, ratio=RATIO, eps=EPS, report=None):
    """実際に進む基の状態に沿った、4·ncyc ステップの積のノルム（周期の終わりごと）。ずらし戻しは使わない。"""
    from prototypes.mac_v3.grid3 import advect_rate3
    fu = Full(kind, n, ratio, eps)
    g, nz, nc = fu.g, fu.nz, n * n
    D = np.zeros((nc, nz))
    G = np.zeros((nz, nc))
    for j in range(nz):
        e = np.zeros(nz)
        e[j] = 1.0
        D[:, j] = g.div(*fu.fields(e)).ravel()
    for j in range(nc):
        e = np.zeros(nc)
        e[j] = 1.0
        G[:, j] = fu.vec(*g.grad(e.reshape(n, n)))
    one, zero = np.ones((n, n)), np.zeros((n, n))
    I = np.eye(nz)

    def massv(f):
        mu, mv = g.face_mass(f)
        return fu.vec(mu, mv)

    def P(f):
        c = g.V / massv(f)
        CG = c[:, None] * G
        return I - CG @ np.linalg.pinv(D @ CG, rcond=1e-12) @ D
    f = fu.f[0]
    w0 = np.sqrt(massv(f))
    P0 = P(f)
    Pi = I.copy()
    out = []
    for s_ in range(4 * ncyc):
        Tk = np.zeros((nz, nz))
        Ak = np.zeros((nz, nz))
        f1 = None
        for j in range(nz):
            e = np.zeros(nz)
            e[j] = 1.0
            du, dv = fu.fields(e)
            f1, tu, tv = fu.T.step(f, du.copy(), dv.copy(), one.copy(), zero.copy(), fu.dt)
            Tk[:, j] = fu.vec(tu, tv)
            ap = advect_rate3(g, f, one + 1e-6 * du, zero + 1e-6 * dv, carry="KA")
            am = advect_rate3(g, f, one - 1e-6 * du, zero - 1e-6 * dv, carry="KA")
            Ak[:, j] = fu.vec((ap[0] - am[0]) / 2e-6, (ap[1] - am[1]) / 2e-6)
        f1 = np.asarray(f1, float)
        P2 = P(f1)
        Pi = (P2 @ Tk @ (I - 0.5 * fu.dt * (I - P0) @ Ak)) @ Pi
        f, P0 = f1, P2
        if s_ % 4 == 3:
            w1 = np.sqrt(massv(f))
            out.append(float(np.linalg.norm(w1[:, None] * Pi / w0[None, :], 2)))
            if report:
                print("    %s：%d 周期の積のノルム %.4f" % (kind, len(out), out[-1]), flush=True)
    return out


def periodic_dev(fu):
    return float(np.abs(fu.f[4] - np.roll(fu.f[0], 1, 0)).max())


def tools():
    ok = {}
    M74 = _load("m74_for88", "482_74_p1c_specific_term.py")
    sync = Full("sync").build()
    r_full = sync.rho()
    r_modes = max(M74.Mode(N, RATIO, m, "KA").build().floquet("P1c") for m in range(1, 16))
    ok["T1"] = abs(r_full - r_modes) <= 1e-4
    print("(T1) 同期：2 次元の全体の固有値の最大 %.6f、波数ごとの最大 %.6f  %s" % (r_full, r_modes, "当たり" if ok["T1"] else "外れ"))
    w2 = max(periodic_dev(Full(k)) for k in ("sync", "behind", "ahead"))
    c1 = chain_norms("sync", 1)[0]
    f1n = sync.power_norms(1)[0]
    ok["T2"] = w2 <= 1e-12 and abs(c1 / f1n - 1.0) <= 1e-8
    print("(T2) sync・behind・ahead の周期からの外れ %.1e（rows は %.1e：周期でない）。同期の 1 周期の積のノルム %.6f、‖F‖ %.6f  %s"
          % (w2, periodic_dev(Full("rows")), c1, f1n, "当たり" if ok["T2"] else "外れ"))
    beh = Full("behind").build()
    rb, nb = beh.rho(), beh.power_norms(1)[0]
    ok["S1 感度"] = rb <= 1.0 + 1e-6 and nb <= 1.0 + 1e-6 and r_full >= 1.05
    print("(S1 感度) 全ての行が後へ：固有値の最大 %.6f、周期の写像のノルム %.6f（同期の固有値 %.6f）  %s" % (rb, nb, r_full, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {"rows": (None, chain_norms("rows", 4, report=True))}
    mx = max(res["rows"][1])
    hit = bool(np.isfinite(mx)) and mx >= 30.0
    out = {"M3 行ごとにずれた基の状態で、周期の写像の冪のノルムが、記録の増幅の桁まで育つ": hit}
    print("(M3)  %s（最大 %.3f）" % ("当たり" if hit else "外れ", mx))
    return out


def main_ref():
    """測るだけ：同期・全ての行が先へ、の周期の写像の固有値と冪のノルム（n = 1〜8）。"""
    for kind in ("sync", "ahead"):
        fu = Full(kind).build()
        print("    %s：周期ごとの固有値の最大 %.6f ｜ ‖Fⁿ‖（n = 1〜8）%s" % (kind, fu.rho(), "・".join("%.3f" % v for v in fu.power_norms(8))), flush=True)


if __name__ == "__main__":
    entry5(tools, main, {"ref": main_ref}, PRED, TOOLS, __file__)
