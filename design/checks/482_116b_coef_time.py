"""#482 順 116 の続き（B の #145 7458060805 の 2：「(γ) 残りの出所の対照（係数を取る時刻だけを変える）：行ってよい」）。#518 の 80.7 節。門つき（`_template.entry9`）。
方式（同一性）：**いまの基準の模型（P1c × 陽的な掃過の輸送。CCD ではない）**。順 53・54 の T2 の配置の格子の模型（`482_53_oblique_lattice.py`・
  `482_54_transport_time_form.py`：斜めの平らな界面の移動、密度比 1000、粘度一様）を、そのまま呼ぶ。**D の小さい模型で、試作ではない。**
問い：#514 の 9.4 節の「輸送を時間について細かくしても残る分」（KAf：輸送は固定の小さい刻みの積、帯の集合も小さい刻みごと。重い相の内部・t = T/4 の
  逐次の差の比が、N = 64 で 3.53・3.49・3.63・3.57・3.80、N = 128 で 3.17〜3.31：τ の 1.7〜1.9 乗）の出所は、**修正の段が質量（係数）を取る時刻**か。
  模型の P1c の修正の段（`Lattice.corr`）は、SDIRK2 の 2 つの段の**両方**で、**ステップの終わりの配置**の面の質量を使う（`step` 363 行：`self.corr(x, …, d1, tau)`）。
対照（変えるのは、質量を取る配置だけ。輸送・運動量の式は同じ）。**修正の段**（予測の段は基準のまま）：
  end    （基準）両方の段：終わりの配置 d₁
  stage  段 1：段の時刻の配置 d + γ(d₁ − d)、段 2：終わりの配置 d₁（＝段の時刻ごとの質量）
  mid    両方の段：ステップの中央の配置
  start  両方の段：始めの配置 d（逆の向きの対照）
 **予測の段**（半ステップの、圧力・粘性だけの段。`step` 341〜346 行の `gp`。修正の段は基準の end のまま）：
  end+p0 （基準）始めの配置 d
  end+ph 半ステップ先の配置 d + W τ/2（半ステップの陰的な段の、終わりの時刻の質量）
  end+p1 ステップの終わりの配置 d₁
型（見込みを当てる配置の型）
  (二相) 密度比 1000。(単相) 密度比 1。
道具の行（`--tools`）
  (K1) 既知の答え：end（基準）・KAf・密度比 1000・N = 64・重い相の内部・t = T/4・k = 0〜6 の比が、#514 の 9.4 節の記録 3.53・3.49・3.63・3.57・3.80 に ±0.02。
       end の解が、親の模型（`L54`）の解と同じ（差 0）。
  (S1 感度) 物差しが 2 次を見る：単相（密度比 1）・KAf・N = 32・k = 0〜3 の比が [3.8, 4.2]（#514 の 9 節：単相は 4.00）。
  (M0) 型ごとの最小の組（印字）：密度比 1000・N = 48・KAf・k = 0〜4 の、4 つの取り方の逐次の差と比（重い相の内部）。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み G0 だけ。M0 の後、段 2 で、対照の見込みを足して固定する。**

実行の記録
  段 1 の初めの版（dca486f。`--tools`、後ろで約 3 分）：道具の行は当たり（K1：比 3.53・3.49・3.63・3.57・3.80 を再現、親の模型との差 0。S1：単相 4.00・4.00）。
    M0（密度比 1000・N = 48・KAf・重い相の内部。差〔k = 0→1 から〕と比）：
      end（基準）5.850e-05・1.540e-05・4.022e-06・1.071e-06（比 3.80・3.83・3.76）
      stage    2.312e-03・1.054e-03・5.199e-04・2.598e-04（2.19・2.03・2.00）、mid 2.358e-03…（2.23・2.03・2.00）、start 5.220e-03…（2.47・2.05・2.00）
    **修正の段の質量を「終わり」以外で取ると、差が 40〜90 倍になり、時間 1 次に落ちる。**「終わり」は、この形（`u⋆` を終わりの質量で作る）で整合する取り方で、
    残りの出所ではない（D の仮説は、最小の組で外れ：見込みを固定する前）。同じ範囲（係数を取る時刻だけ）の対照として、予測の段の質量の配置
    （始め〔基準〕・半ステップ先・終わり）を足す。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

_spec = importlib.util.spec_from_file_location("p54", os.path.join(_here, "482_54_transport_time_form.py"))
P54 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P54)
M = P54.M
GAMMA = M.GAMMA
TYPES = ["二相（密度比 1000）", "単相（密度比 1）"]
T2, T1 = TYPES
REC_KAF_64 = (3.53, 3.49, 3.63, 3.57, 3.80)          # #514 の 9.4 節（N = 64、重い相の内部、t = T/4、k = 0〜6 の差の比）

TOOLS = {
    "K1": {"長さ": "N = 64、t = T/4、k = 0〜6（記録と同じ）"},
    "S1 感度": {"長さ": "N = 32、t = T/4、k = 0〜3"},
    "M0": {"長さ": "N = 48、t = T/4、k = 0〜4（印字だけ）"},
}

PRED = {
    "G0 単相（質量が一様）では、係数を取る時刻を変えても、解は同じ": {
        "線": "密度比 1・KAf・N = 32・t = T/4・k = 0・1：stage・mid・start の解と、end の解の差の最大 ≤ 1e-11",
        "見積もり": "面の質量が、どの配置でも同じ値（密度比 1）：修正の段の行列が同じ。恒等式",
        "感度": "S1 感度",
        "時刻": "t = T/4（刻みは T/(148·2^k) の整数倍で厳密）",
        "退化": "該当しない",
        "床": "該当しない：恒等式（丸め）",
        "型": [T1],
        "軸": {"取り方": ["stage", "mid", "start"]},
        "最小": {T1: "該当しない：見積もりではなく、恒等式（質量が一様）。この読む行そのものが最小の組"},
    },
}


class LC(P54.L54):
    """修正の段（cmode："end"・"stage"・"mid"・"start"）と、予測の段（pmode："p0"＝始めの配置〔基準〕・"ph"＝半ステップ先の配置・"p1"＝終わりの配置）が
    質量を取る配置だけを変えた P1c。ほかは親の `step` と同じ式。"""
    cmode = "end"
    pmode = "p0"

    def step(self, form, x, d, tau, tmode):
        if form != "P1c" or (self.cmode == "end" and self.pmode == "p0"):
            return super().step(form, x, d, tau, tmode)
        N = self.N
        Mv0 = np.concatenate(self.face_rho(self.cell_rho(d)))
        dp = {"p0": d, "ph": d + 0.5 * M.W * tau, "p1": d + M.W * tau}[self.pmode]
        Mp = np.concatenate(self.face_rho(self.cell_rho(dp)))
        ac = np.concatenate(self.rate(x[:N], x[N:], d, tmode))
        _, pP = self.stage(x + 0.5 * tau * ac, dp, 0.5 * tau)
        ub, pb = self.stage(x, dp, 0.5 * tau)
        ud = ub - 0.5 * tau * (self.Gm @ (pP - pb)) / Mp
        u1, v1, d1 = self.transport(ud[:N], ud[N:], d, tau, tmode)
        assert abs(d1 - (d + M.W * tau)) <= 1e-12
        Tu = np.concatenate([u1, v1])
        Mv1 = np.concatenate(self.face_rho(self.cell_rho(d1)))
        us = Tu + (Mv0 / Mv1) * (x - ud)
        a = (us - x) / tau
        dA, dB = {"end": (d1, d1), "stage": (d + GAMMA * (d1 - d), d1), "mid": (d + 0.5 * (d1 - d), d + 0.5 * (d1 - d)), "start": (d, d)}[self.cmode]
        U1, _ = self.stage(x + GAMMA * tau * a, dA, GAMMA * tau)
        k1 = (U1 - x) / (GAMMA * tau)
        U2, _ = self.stage(x + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * a, dB, GAMMA * tau)
        return U2, d1


def runs(N, ratio, cmode, ks, frac=0.25, tmode="KAf", parent=False):
    L = P54.L54(N, ratio, True) if parent else LC(N, ratio, True)
    if not parent:
        L.cmode, _, pm = cmode.partition("+")
        L.pmode = pm or "p0"
    x0 = L.initial(ratio)
    xs = [L.run("P1c", k, tmode, x0, frac) for k in ks]
    return L, xs


def diffs(N, ratio, cmode, ks, frac=0.25, tmode="KAf"):
    L, xs = runs(N, ratio, cmode, ks, frac, tmode)
    reg = L.regions(xs[0][1])
    return {name: [float(np.sqrt(np.mean((xs[i][0] - xs[i + 1][0])[mk] ** 2))) for i in range(len(ks) - 1)] for name, mk in reg.items()}


def ratios(d):
    return [d[i] / d[i + 1] for i in range(len(d) - 1)]


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    d = diffs(64, 1000.0, "end", range(7))["重い相の内部"]
    r = ratios(d)
    _, xa = runs(32, 1000.0, "end", (0, 1))
    _, xb = runs(32, 1000.0, "end", (0, 1), parent=True)
    same = max(float(np.abs(xa[i][0] - xb[i][0]).max()) for i in range(2))
    ok["K1"] = all(abs(a - b) <= 0.02 for a, b in zip(r, REC_KAF_64)) and same == 0.0
    print("(K1) end・KAf・密度比 1000・N = 64・重い相の内部：差 %s、比 %s（記録 %s）。親の模型との差 %.1e  %s"
          % ("・".join("%.3e" % v for v in d), "・".join("%.2f" % v for v in r), "・".join("%.2f" % v for v in REC_KAF_64), same, "当たり" if ok["K1"] else "外れ"))
    d1 = diffs(32, 1.0, "end", range(4))["全て"]
    r1 = ratios(d1)
    ok["S1 感度"] = all(3.8 <= v <= 4.2 for v in r1)
    print("(S1 感度) 単相・KAf・N = 32：差 %s、比 %s  %s" % ("・".join("%.3e" % v for v in d1), "・".join("%.2f" % v for v in r1), "当たり" if ok["S1 感度"] else "外れ"))
    for cm in ("end", "stage", "mid", "start", "end+ph", "end+p1"):
        dd = diffs(48, 1000.0, cm, range(5))
        print("(M0) 密度比 1000・N = 48・%-6s：重い相の内部の差 %s、比 %s｜帯の比 %s"
              % (cm, "・".join("%.3e" % v for v in dd["重い相の内部"]), "・".join("%.2f" % v for v in ratios(dd["重い相の内部"])), "・".join("%.2f" % v for v in ratios(dd["帯"]))))
    ok["M0"] = True
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    _, xe = runs(32, 1.0, "end", (0, 1))
    worst = 0.0
    for cm in ("stage", "mid", "start"):
        _, xc = runs(32, 1.0, cm, (0, 1))
        worst = max(worst, max(float(np.abs(xc[i][0] - xe[i][0]).max()) for i in range(2)))
    hit = worst <= 1e-11
    print("G0：単相・N = 32：stage・mid・start と end の解の差の最大 %.1e  %s" % (worst, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("G0")][0]] = hit
    return res


if __name__ == "__main__":
    entry9(tools, main, {}, PRED, TOOLS, __file__)
