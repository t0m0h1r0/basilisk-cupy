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
  段 1（b612b34。`--tools`、後ろで約 5 分）：道具の行は当たり。足した M0（N = 48）：
      end+ph 5.542e-05・1.382e-05・3.393e-06・8.589e-07（比 4.01・4.07・3.95）、帯の比 5.61・4.19・3.83（基準の帯 2.63・2.61・3.09）
      end+p1 8.816e-05・2.025e-05・4.753e-06・1.146e-06（比 4.35・4.26・4.15）、帯の比 4.14・3.98・4.05
    **予測の段の質量を、半ステップ先（か終わり）の配置で取ると、比が 4 に戻る。**
  段 2（01dffa7。見込み G1〜G3 を固定）→ 読む行（`--read`、後ろで約 9 分）：**見込み 4 本、外れ 1 本（G2）**。`--ack … 1`。
    G0 当たり：単相の差 0。
    G1 当たり（線の内）：N = 64・end+ph：重い相の内部の差 4.461e-05・1.135e-05・3.065e-06・7.698e-07・2.047e-07・4.685e-08（比 3.93・3.70・3.98・3.76・4.37）、
              帯 2.790e-04・4.906e-05・1.084e-05・2.871e-06・7.803e-07・2.223e-07（比 5.69・4.53・3.77・3.68・3.51）。基準の帯の比 3.41・2.45・2.78・3.16・3.28。
    G2 外れ：N = 64・end+p1：比 4.46・4.16・4.28・4.16・4.70（線 [3.8, 4.7] を、最後の 1 つが越えた）。帯 4.12・3.93・4.01・4.10・4.13。
    G3 当たり：stage 3.180e-03…（比 2.40・2.06・2.01）、mid 3.263e-03…（2.44・2.08・2.01）、start 8.702e-03…（3.19・2.13・2.01）。
  測るだけの行 `--measure more`（01dffa7）：
    (a) N = 128・KAf・密度比 1000：end 4.568e-05・1.442e-05・4.555e-06・1.418e-06・4.315e-07（比 3.17・3.17・3.21・3.29。帯 4.72・3.48・2.96・2.84）、
        end+ph 4.193e-05・1.043e-05・2.834e-06・8.299e-07・2.495e-07（比 4.02・3.68・3.41・3.33。帯 5.07・4.86・4.06・3.56）。
    (b) N = 64・KA1：end 比 1.88・2.16（帯 2.00・2.03）、end+ph 1.87・2.16（2.14・2.06）。
    (c) N = 64・KAf・密度比 10：end 3.68・3.57・3.94（帯 2.73・2.99・3.29）、end+ph 3.93・3.72・4.12（4.04・3.72・3.63）。
    読み：**N = 128 では、end+ph の比は細かい刻みで基準の値（3.3）へ戻る。G1 の題の「2 次に戻る」は、この測りと合わない（取り下げる）。**
          残りの出所は、質量を取る時刻の取り替えでは、特定できなかった。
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
    # ---- 段 2（道具の行 M0〔版 b612b34〕の後に足して固定。G0 は変えていない。N = 64 の、基準の外の取り方の値は、まだ見ていない）
    "G1 予測の段の質量を「半ステップ先の配置」で取ると、輸送を理想にした時の残り（(γ)）が消えて、時間 2 次に戻る": {
        "線": "end+ph・KAf・密度比 1000・N = 64・t = T/4・k = 0〜6：重い相の内部の比 5 つが全て [3.7, 4.4]、帯の比のうち k ≥ 1 の 4 つが [3.4, 4.6]。"
              "重い相の内部の差（k = 0 → 1）が、基準（end）の 4.840e-05 の 1.1 倍以下",
        "見積もり": "予測の段は、半ステップの陰的な段（圧力・粘性）で、その終わりの時刻 t_n + τ/2 の質量を使うのが整合（修正の段で「終わり」が整合だったのと同じ理由）。"
                  "基準は始めの配置：帯のセル（質量が 1 ステップで大きく変わる）で、τ の 1 次のずれ。M0（N = 48）：比 4.01・4.07・3.95（基準 3.80・3.83・3.76）、帯 5.61・4.19・3.83（基準 2.63・2.61・3.09）",
        "感度": "S1 感度",
        "時刻": "t = T/4（刻みは T/(148·2^k) で厳密。輸送は固定の小さい刻みの積）",
        "退化": "差が 1e-10 より小さい組は読まない（最小の見込み：k = 5 → 6 で 8e-8）",
        "床": 100,
        "型": [T2],
        "軸": {"格子": [64], "k": [0, 1, 2, 3, 4, 5, 6], "取り方": ["end+ph"]},
        "最小": {T2: {"組": "この台本の M0：N = 48、k = 0〜4、end+ph：重い相の内部の差 5.542e-05・1.382e-05・3.393e-06・8.589e-07（比 4.01・4.07・3.95）、帯の比 5.61・4.19・3.83", "値": 4.01, "式": 4.0,
                      "軸の値": {"格子": [48], "k": [0, 1, 2, 3, 4], "取り方": ["end+ph"]}}},
    },
    "G2 予測の段の質量を「ステップの終わりの配置」で取っても、2 次の側（比は 4 より少し上）": {
        "線": "end+p1・同じ組：重い相の内部の比 5 つが全て [3.8, 4.7]",
        "見積もり": "M0（N = 48）：4.35・4.26・4.15（帯 4.14・3.98・4.05）。差は end+ph の 1.3〜1.6 倍",
        "感度": "S1 感度",
        "時刻": "t = T/4",
        "退化": "差が 1e-10 より小さい組は読まない",
        "床": 100,
        "型": [T2],
        "軸": {"格子": [64], "k": [0, 1, 2, 3, 4, 5, 6], "取り方": ["end+p1"]},
        "最小": {T2: {"組": "この台本の M0：N = 48、k = 0〜4、end+p1：差 8.816e-05・2.025e-05・4.753e-06・1.146e-06（比 4.35・4.26・4.15）", "値": 4.26, "式": 4.0,
                      "軸の値": {"格子": [48], "k": [0, 1, 2, 3, 4], "取り方": ["end+p1"]}}},
    },
    "G3 修正の段の質量を「終わり」以外で取ると、時間 1 次に落ち、差は 10 倍以上になる": {
        "線": "stage・mid・start・KAf・密度比 1000・N = 64・t = T/4・k = 0〜4：重い相の内部の比のうち k ≥ 1 の 3 つが [1.8, 2.3]、差（k = 0 → 1）が基準の 10 倍以上",
        "見積もり": "修正の段は、運動量の形（`u⋆` を終わりの質量で作る）：終わりの質量が整合。M0（N = 48）：stage 2.19・2.03・2.00、mid 2.23・2.03・2.00、start 2.47・2.05・2.00。差は基準の 40〜90 倍",
        "感度": "S1 感度",
        "時刻": "t = T/4",
        "退化": "該当しない",
        "床": 1000,
        "型": [T2],
        "軸": {"格子": [64], "k": [0, 1, 2, 3, 4], "取り方": ["stage", "mid", "start"]},
        "最小": {T2: {"組": "この台本の M0：N = 48、k = 0〜4、stage・mid・start：比 2.19・2.03・2.00／2.23・2.03・2.00／2.47・2.05・2.00", "値": 2.03, "式": 2.0,
                      "軸の値": {"格子": [48], "k": [0, 1, 2, 3, 4], "取り方": ["stage", "mid", "start"]}}},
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
    key = lambda p: [k for k in PRED if k.startswith(p)][0]                # noqa: E731
    base = diffs(64, 1000.0, "end", range(7))
    out = {}
    for cm in ("end+ph", "end+p1"):
        out[cm] = diffs(64, 1000.0, cm, range(7))
        print("    N = 64・%s：重い相の内部の差 %s、比 %s｜帯の差 %s、比 %s"
              % (cm, "・".join("%.3e" % v for v in out[cm]["重い相の内部"]), "・".join("%.2f" % v for v in ratios(out[cm]["重い相の内部"])),
                 "・".join("%.3e" % v for v in out[cm]["帯"]), "・".join("%.2f" % v for v in ratios(out[cm]["帯"]))))
    print("    N = 64・end（基準）：重い相の内部の比 %s｜帯の差 %s、比 %s"
          % ("・".join("%.2f" % v for v in ratios(base["重い相の内部"])), "・".join("%.3e" % v for v in base["帯"]), "・".join("%.2f" % v for v in ratios(base["帯"]))))
    d = out["end+ph"]
    live = min(d["重い相の内部"]) >= 1e-10
    hit = live and all(3.7 <= v <= 4.4 for v in ratios(d["重い相の内部"])) and all(3.4 <= v <= 4.6 for v in ratios(d["帯"])[1:]) and d["重い相の内部"][0] <= 1.1 * base["重い相の内部"][0]
    print("G1  %s" % ("当たり" if hit else "外れ"))
    res[key("G1")] = hit
    hit = all(3.8 <= v <= 4.7 for v in ratios(out["end+p1"]["重い相の内部"]))
    print("G2  %s" % ("当たり" if hit else "外れ"))
    res[key("G2")] = hit
    hit = True
    for cm in ("stage", "mid", "start"):
        dd = diffs(64, 1000.0, cm, range(5))["重い相の内部"]
        rr = ratios(dd)
        hit = hit and all(1.8 <= v <= 2.3 for v in rr[1:]) and dd[0] >= 10 * base["重い相の内部"][0]
        print("    N = 64・%s：差 %s、比 %s" % (cm, "・".join("%.3e" % v for v in dd), "・".join("%.2f" % v for v in rr)))
    print("G3  %s" % ("当たり" if hit else "外れ"))
    res[key("G3")] = hit
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_more():
    """(a) N = 128・KAf・密度比 1000・k = 0〜5 の end と end+ph。(b) 試作と同じ輸送（KA1：1 ステップの掃過）・N = 64・k = 0〜3 の end と end+ph
    （輸送の分 (α)(β) が主な時に、予測の段の直しがどれだけ効くか）。(c) 密度比 10・N = 64・KAf・k = 0〜4 の end と end+ph。"""
    for nm, N, ratio, tmode, ks in (("(a) N = 128・KAf・密度比 1000", 128, 1000.0, "KAf", range(6)), ("(b) N = 64・KA1・密度比 1000", 64, 1000.0, "KA1", range(4)),
                                    ("(c) N = 64・KAf・密度比 10", 64, 10.0, "KAf", range(5))):
        for cm in ("end", "end+ph"):
            dd = diffs(N, ratio, cm, ks, tmode=tmode)
            print("%s・%s：重い相の内部の差 %s、比 %s｜帯の比 %s"
                  % (nm, cm, "・".join("%.3e" % v for v in dd["重い相の内部"]), "・".join("%.2f" % v for v in ratios(dd["重い相の内部"])), "・".join("%.2f" % v for v in ratios(dd["帯"]))))


if __name__ == "__main__":
    entry9(tools, main, {"more": measure_more}, PRED, TOOLS, __file__)


