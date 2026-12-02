"""#482 順 58：固定の格子の時間の次数の「読み方」の点検（道具を先に）。T2 の配置の模型（順 57 の `L57`。帯の集合の判定は直した形）を道具の台にして、
試作の語の規則（`design/checks/319_dt_coefficient.py` の `grid_word`、最大のノルム。`prototypes/mac_v3/v5c_t2_n128.py` の頭の注の Reading (i) が使う物）を、答えの分かっている形に当てる。
門つき（`_template.entry3`）。**D の小さい模型で、試作ではない。未監修。仕様の案まで（決めるのは F、測り方の確かめは E）。**

語の規則の代数（`grid_word` の 155〜170 行から。差 d_0・d_1・d_2 が同じ向きで、比 ρ_0 = d_0/d_1、ρ = d_1/d_2 の時）
  φ = ‖a_1‖ dt0/8 ÷ ‖d_2‖ = (4 − ρ)/2。「時間 2 次」= φ ≤ 0.1 かつ b の食い違い ≤ 0.2 ⇔ ρ ≥ 3.8 かつ |ρ(ρ_0 − 2)/(4(ρ − 2)) − 1| ≤ 0.2（ρ_0 = ρ なら ρ ∈ [3.8, 4.8]）。
  「時間 1 次」= φ > 0.1 かつ a の食い違い ≤ 0.2 ⇔ |ρ(4 − ρ_0)/(2(4 − ρ)) − 1| ≤ 0.2（ρ_0 = ρ なら ρ ∈ [1.6, 2.4]）。**比が 2.4〜3.8 の列は「定まらない」。**

形（P1c。輸送の記号は順 57 の台本）
  LIN ：L(τ/2) = 理想の集合を τ/2 だけ一様に遅らせた形（厳密に τ の 1 次の項 (τ/2) Σ w_j を持つ。位相の偶然が無い）
  KA1 ：試作の形（1 次の項 = 運ぶ値の時刻 + 集合の時刻）
  S0  ：輸送は細かく、集合だけステップの始め（1 次の項は集合の時刻だけ。位相に依る）
  F   ：理想（輸送の側の 1 次の項を持たない。残りは順 57 の (iii)：比 3.0〜3.5）
  単相 F：密度比 1（厳密に 2 次：比 4.00）
配置：界面の始めの位置 a（T2 そのまま = 0、と (j + 0.137)/8、j = 0〜7）× 刻みの基 m0（T2 = 148、通約しにくい 151）。読む時刻は T·round(m0/4)/m0（m0 = 148 で T/4：界面が面の上に戻る時刻）。
  刻み τ_k = T/(m0·2^k)、k = 0〜3。領域は試作と同じ 3 つ（終わりの時刻の配置で分ける）。

2 段の実行
  1 段目 `--tools`
    (T1) 規則の答えの分かっている列：合成の場 u_k = A τ_k² v + B τ_k w で、B = 0 → QUADRATIC、A = 0 → LINEAR、τ^1.7 の列 → UNSETTLED。
    (S1 感度) 2 次の列に、d_2 に占める割合 0.3 の 1 次の項を足すと QUADRATIC でなくなる。割合 0.03 では QUADRATIC のまま。
    (T2) 模型の答えの分かっている行：単相 F は、N = 32・(a, m0) = (0, 148)・(0.517, 151) で QUADRATIC。
    (S5 感度) 時刻をずらす読み：同じ時刻どうしの差の変化は 0、1 ステップずらすと 0 でない（N = 32、KA1）。
    (T5) 通し：読む行の形の全てを、N = 32 の 1 配置で（値は出さない）。
  1 段目の実行の記録（コミット cddc05f。`--tools` を単独の命令で、終了の値 0、42 秒。1 回で全て当たり）
    (T1) 規則：τ² → QUADRATIC、τ → LINEAR、τ^1.7 → UNSETTLED ｜ (S1 感度) 割合 0.3 → LINEAR、0.03 → QUADRATIC ｜ (T2) 単相 F の語：QUADRATIC・QUADRATIC
    (S5 感度) 同じ時刻どうしの変化の最大 0.0e+00、1 ステップずらした時 7.7e-02 ｜ (T5) 通し：有限 True
  2 段目（`--part A|B|C`）の見込み：下の PRED。
  2 段目の実行の記録（語の数は、18 配置のうち）
    (A) N = 32・LIN：重い相の内部 LINEAR 15・UNSETTLED 3 ｜ 帯 LINEAR 9・UNSETTLED 9 ｜ 軽い相の内部 LINEAR 9・UNSETTLED 9。T2 そのまま：LINEAR・LINEAR・LINEAR
    (A) N = 32・KA1：重い相の内部 UNSETTLED 18 ｜ 帯 LINEAR 3・UNSETTLED 15 ｜ 軽い相の内部 LINEAR 8・UNSETTLED 10。T2 そのまま：UNSETTLED・LINEAR・UNSETTLED（最大の差 3.54e-03・1.21e-03・7.71e-04 ｜ 3.73e-03・1.90e-03・9.27e-04 ｜ 1.31e-03・7.58e-04・3.65e-04）
    (A) N = 32・S0：全て UNSETTLED（18・18・18）。N = 32・F：全て UNSETTLED（18・18・18。T2 そのままの最大の差 1.33e-04・3.64e-05・9.40e-06 ｜ 1.47e-04・6.52e-05・2.16e-05 ｜ 1.39e-04・5.86e-05・1.83e-05）
    (A) N = 64・LIN：重い相の内部 LINEAR 15・UNSETTLED 3 ｜ 帯 LINEAR 5・UNSETTLED 13 ｜ 軽い相の内部 LINEAR 8・UNSETTLED 10。T2 そのまま：LINEAR・LINEAR・LINEAR
    (A) N = 64・KA1：重い相の内部 UNSETTLED 18 ｜ 帯 LINEAR 8・UNSETTLED 10 ｜ 軽い相の内部 LINEAR 5・UNSETTLED 13。T2 そのまま：UNSETTLED・LINEAR・LINEAR（最大の差 1.52e-03・8.57e-04・3.74e-04 ｜ 1.91e-03・9.44e-04・4.64e-04 ｜ 1.04e-03・5.38e-04・2.71e-04）
    (A) N = 64・S0：重い相の内部 LINEAR 1・UNSETTLED 17 ｜ 帯 LINEAR 1・UNSETTLED 17 ｜ 軽い相の内部 UNSETTLED 18。N = 64・F：全て UNSETTLED（T2 そのままの最大の差 1.45e-04・4.40e-05・1.28e-05 ｜ 2.21e-04・7.34e-05・2.36e-05 ｜ 9.84e-05・4.41e-05・2.16e-05）
    **H2：外れ**（LIN が LINEAR：N = 32 で重い相の内部 15/18・帯 9/18、N = 64 で 15/18・5/18）。**H4：当たり**（N = 64 の F が QUADRATIC：0/18・0/18）。
    (B) N = 64：t = T の最大の差（重い相の内部）5.493e-04・2.857e-04・1.320e-04 → T + τ_0 で 6.119e-04・3.061e-04・1.443e-04、（帯）5.845e-04・2.917e-04・1.398e-04 → 5.826e-04・2.992e-04・1.426e-04。差の変化の最大 0.114、比の変化の最大 0.076
    (B) N = 128：（重い相の内部）2.439e-04・1.154e-04・5.425e-05 → T + 3 τ_0 で 2.579e-04・1.117e-04・5.427e-05、（帯）2.019e-04・1.018e-04・4.918e-05 → 2.277e-04・1.044e-04・5.189e-05。差の変化の最大 0.128、比の変化の最大 0.197
    **H5：当たり。**
    H2 の外れの後の切り分け（見込み G1。この記録のコミットの後、実行の前に固定）：道具の形 LIN（一様な遅れ τ/2）は、終わりの時刻の直前（τ/2 より近く）に事象が在る配置で、その事象の遅れを打ち切る
      （順 57 の P1 と同じ。打ち切られた分は τ に比例しない）。実際の形（集合をステップの始めで取る）には、この打ち切りは無い。遅れを「進み」に替えた形 LINa = L(−τ/2) で読み直す。
    (C)（LINa = 進みの形。語の数は 18 配置のうち。「最大 ‖ 2 乗平均」の順。束ねた語 = 位置 9 通りの場をつないで 1 つの語にした物：重い相の内部・帯・軽い相の内部）
      N = 32・LINa：LINEAR 17・8・13 ‖ 17・12・14。束ねた語：基 148 で LINEAR・UNSETTLED・UNSETTLED ‖ LINEAR・LINEAR・UNSETTLED、基 151 で全て UNSETTLED
      N = 32・KA1：LINEAR 0・3・8 ‖ 0・5・6。N = 32・S0：0・0・0 ‖ 0・0・4。N = 32・F：全て UNSETTLED。束ねた語は、KA1・S0・F とも、基 148・151、最大・2 乗平均の全てで UNSETTLED
      N = 64・LINa：LINEAR 16・5・10 ‖ 16・11・10。N = 64・KA1：0・8・5 ‖ 1・9・12。N = 64・S0：1・1・0 ‖ 1・1・4。N = 64・F：全て UNSETTLED
      **G1 切り分け：外れ**（N = 64・LINa・最大のノルム：重い相の内部 16/18、帯 5/18）。打ち切りは、H2 の外れの理由ではなかった。帯で LINEAR と読まれない理由は、分かっていない。
    (D) 記録だけ（見込みなし。18 配置での比の範囲）
      (D) N = 64・LINa・最大：重い相の内部 ρ_0 1.80〜3.12（中央 1.95）、ρ 1.91〜2.03（中央 1.98） ｜ 帯 ρ_0 1.84〜2.06（中央 1.98）、ρ 1.97〜2.00（中央 1.98）
      (D) N = 64・LINa・2 乗平均：重い相の内部 ρ_0 1.93〜2.73（中央 2.05）、ρ 1.97〜2.05（中央 2.03） ｜ 帯 ρ_0 1.69〜2.05（中央 1.80）、ρ 1.87〜2.05（中央 1.91）
      (D) N = 64・KA1・最大：重い相の内部 ρ_0 1.06〜3.31（中央 1.84）、ρ 0.95〜3.15（中央 2.08） ｜ 帯 ρ_0 1.78〜2.18（中央 2.00）、ρ 1.84〜2.14（中央 2.02）
      (D) N = 64・KA1・2 乗平均：重い相の内部 ρ_0 1.50〜2.79（中央 1.91）、ρ 1.48〜2.54（中央 2.01） ｜ 帯 ρ_0 1.87〜2.22（中央 1.98）、ρ 1.91〜2.15（中央 2.06）
      (D) N = 64・S0・最大：重い相の内部 ρ_0 0.76〜5.38（中央 1.78）、ρ 0.72〜4.70（中央 2.18） ｜ 帯 ρ_0 1.86〜2.45（中央 2.18）、ρ 1.82〜2.34（中央 2.04）
      (D) N = 64・S0・2 乗平均：重い相の内部 ρ_0 1.05〜3.95（中央 1.79）、ρ 1.19〜3.48（中央 2.05） ｜ 帯 ρ_0 1.75〜2.58（中央 2.21）、ρ 1.74〜2.33（中央 2.09）
      (D) N = 64・F・最大：重い相の内部 ρ_0 2.64〜3.66（中央 3.40）、ρ 3.14〜4.09（中央 3.49） ｜ 帯 ρ_0 0.80〜6.72（中央 4.01）、ρ 1.30〜3.40（中央 3.01）
      (D) N = 64・F・2 乗平均：重い相の内部 ρ_0 3.03〜3.69（中央 3.58）、ρ 3.31〜3.84（中央 3.60） ｜ 帯 ρ_0 0.98〜6.43（中央 3.38）、ρ 1.43〜3.63（中央 2.68）
    見込み 4 本：当たり 2（H4・H5）、外れ 2（H2・G1）。
"""

from __future__ import annotations

import importlib.util
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


M57 = _load("m57", "482_57_switch_time.py")
DC = _load("dc319", "319_dt_coefficient.py")
from _template import entry3, time_phase_table  # noqa: E402

T_PER = M57.T_PER
REG = ("重い相の内部", "帯", "軽い相の内部")
A_LIST = (0.0,) + tuple((j + 0.137) / 8.0 for j in range(8))
M0_LIST = (148, 151)
FORMS = ("LIN", "KA1", "S0", "F")

PRED = {
    "H2 厳密な 1 次の項を持つ形（LIN）": {
        "線": "密度比 1000、N = 32・64、18 配置（a 9 通り × m0 2 通り）：LIN の語が、重い相の内部と帯で LINEAR である配置が、N ごと・領域ごとに 90 % 以上（17/18 以上）",
        "見積もり": "1 次の項の d_2 に占める割合：順 57 の記録で (τ_0/16)‖Σ w_j‖ ≈ KAfs の d_2 = 2.6e-5（N = 64、t = T）に対し、理想の形の d_2 = 3.0e-6 → φ ≈ 0.9（線 0.1 の 9 倍）。位相の偶然が無いので a の食い違いは 0.05 程度",
        "感度": "S1 感度",
        "時刻": "配置の中に、面の上（a = 0・m0 = 148：T/4 で界面が格子の点に戻る）と、面からずれた例（a = (j + 0.137)/8、m0 = 151）の両方が入っている。割合は全部で数える",
    },
    "G1 切り分け（道具の形を、打ち切りの無い形に）": {
        "線": "密度比 1000、N = 64、18 配置：LINa = L(−τ/2)（理想の集合を τ/2 だけ一様に進めた形）の語が、最大のノルムで、重い相の内部と帯で LINEAR である配置が 17/18 以上。N = 32・2 乗平均の語・位置を束ねた語は記録だけ",
        "見積もり": "進みには終わりの時刻での打ち切りが無いので、1 次の項は厳密に (τ/2) Σ w_j。規則は 2 次の項を厳密に除くので、a の食い違いは 3 次の項だけ：C² ≈ (0.22)² ≈ 0.05（k = 0 の進みは 0.22 セル）。線 0.2 の 1/4",
        "感度": "S1 感度",
        "時刻": "H2 と同じ 18 配置（面の上の配置と、ずれた配置の両方を数える）",
    },
    "H4 理想の形（F。輸送の側の 1 次の項が無い）": {
        "線": "密度比 1000、N = 64、18 配置：F の語が QUADRATIC である配置が、重い相の内部・帯のどちらでも 10 % 以下（1/18 以下）。N = 32 は記録だけ",
        "見積もり": "順 54・57 の記録：N = 64・t = T/4 の比は重い相の内部 3.53・3.49、帯 3.41・2.45。規則の代数では比 2.4〜3.8 は「定まらない」。N = 32 は 3.67・4.06（順 53）で、QUADRATIC に入りうるので線を置かない",
        "感度": "S1 感度",
        "時刻": "H2 と同じ（面の上の配置と、ずれた配置の両方を数える）",
    },
    "H5 読む時刻をずらした時の影響（F の足し）": {
        "線": "KA1・密度比 1000・a = 0・m0 = 148：t = T と、ずらした時刻（N = 64：T + τ_0〔0.43 セル〕、N = 128：T + 3 τ_0〔2.59 セル：端数 0.59〕）で、最大のノルムの差 d_k（k = 0・1・2、重い相の内部と帯）の変化 |d′/d − 1| が、N = 64 で 0.25 以下、N = 128 で 0.15 以下。比 d_k/d_{k+1} の変化は 0.25 以下",
        "見積もり": "KA1 の Δt の 1 次 = 運ぶ値の時刻の分（なめらか）+ 集合の時刻の分（直近の事象 1 つが約 1/3：順 57）。集合の分の割合は N = 64 で 0.55、N = 128 で 0.03（順 57 の P2・P3 の記録）。N = 64：0.55 × 1/3 ≈ 0.18。N = 128：0.01 + なめらかな分の数 %。C の試作での値（N = 32）は 2〜13 %（#526）",
        "感度": "S5 感度",
        "時刻": "この行そのものが、面の上の時刻（T）と、ずれた時刻の比べ",
    },
}


def series(args):
    """1 配置・1 形の、k = 0〜3 の場と領域。戻り値：(場の並び, 領域, dt0)。"""
    N, ratio, a, m0, form, n0 = args
    L = M57.L57(N, ratio, a, 6, "D", True, m0)
    x0 = L.initial(ratio)
    frac = n0 / m0
    xs = []
    for k in range(4):
        tau = T_PER / (m0 * 2**k)
        mode = {"LIN": ("L", 0.5 * tau), "LINa": ("L", -0.5 * tau), "KA1": "KA1", "S0": ("S", 0.0), "F": ("F",)}[form]
        x, d = L.run("P1c", k, mode, x0, frac)
        xs.append(x)
    reg = L.regions(d)
    return xs, reg, T_PER / m0


def words(xs, reg, dt0):
    out = {}
    for name, mk in reg.items():
        if mk.sum() < 2:
            out[name] = ("領域が小さい", [float("nan")] * 3)
            continue
        w, _, info = DC.grid_word([x[mk] for x in xs], dt0, 0.0, None, "max")
        out[name] = (w, info["d"])
    return out


def _job(args):
    xs, reg, dt0 = series(args)
    return args, words(xs, reg, dt0)


def scan(N, ratio=1000.0, forms=FORMS):
    jobs = [(N, ratio, a, m0, f, int(round(m0 / 4))) for a in A_LIST for m0 in M0_LIST for f in forms]
    with Pool(9) as pool:
        return dict(pool.map(_job, jobs))


def tools():
    ok = {}
    rng = np.random.default_rng(5)
    v, w = rng.normal(size=40), rng.normal(size=40)
    dt0 = 1.0
    taus = [dt0 / 2**k for k in range(4)]
    wq = DC.grid_word([t**2 * v for t in taus], dt0)[0]
    wl = DC.grid_word([t * w for t in taus], dt0)[0]
    wu = DC.grid_word([t**1.7 * v for t in taus], dt0)[0]
    ok["T1"] = (wq, wl, wu) == ("QUADRATIC", "LINEAR", "UNSETTLED")
    print("(T1) 規則：τ² → %s、τ → %s、τ^1.7 → %s  %s" % (wq, wl, wu, "当たり" if ok["T1"] else "外れ"))
    # 1 次の項の d_2 に占める割合 s：d_2 = (3/64) A v + (1/8) B w。v = w として B/A を決める
    res = []
    for share in (0.3, 0.03):
        B = share / (1.0 - share) * (3.0 / 64.0) / (1.0 / 8.0)
        res.append(DC.grid_word([t**2 * v + B * t * v for t in taus], dt0)[0])
    ok["S1 感度"] = res[0] != "QUADRATIC" and res[1] == "QUADRATIC"
    print("(S1 感度) 2 次の列に 1 次の項を足す：割合 0.3 → %s、0.03 → %s  %s" % (res[0], res[1], "当たり" if ok["S1 感度"] else "外れ"))
    t2 = []
    for a, m0 in ((0.0, 148), (0.517, 151)):
        xs, reg, d0 = series((32, 1.0, a, m0, "F", int(round(m0 / 4))))
        t2.append(words(xs, reg, d0)["全て"][0])
    ok["T2"] = all(x == "QUADRATIC" for x in t2)
    print("(T2) 単相 F の語：%s  %s" % ("・".join(t2), "当たり" if ok["T2"] else "外れ"))
    s5 = shift_change(32, 148, 148, 149)
    s0 = shift_change(32, 148, 148, 148)
    ok["S5 感度"] = max(s0["変化"]) == 0.0 and max(s5["変化"]) > 1e-4
    print("(S5 感度) 同じ時刻どうしの変化の最大 %.1e、1 ステップずらした時 %.1e  %s" % (max(s0["変化"]), max(s5["変化"]), "当たり" if ok["S5 感度"] else "外れ"))
    fin = True
    for f in FORMS:
        xs, reg, d0 = series((32, 1000.0, 0.137 / 8, 151, f, 38))
        fin &= all(bool(np.isfinite(x).all()) for x in xs) and len(words(xs, reg, d0)) == 3
    ok["T5"] = fin
    print("(T5) 通し：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def _dmax(N, n0):
    xs, reg, _ = series((N, 1000.0, 0.0, 148, "KA1", n0))
    return {r: [float(np.abs(xs[k][reg[r]] - xs[k + 1][reg[r]]).max()) for k in range(3)] for r in ("重い相の内部", "帯")}


def shift_change(N, m0, n_a, n_b):
    A, B = _dmax(N, n_a), _dmax(N, n_b)
    chg, rchg = [], []
    for r in A:
        chg += [abs(B[r][k] / A[r][k] - 1.0) for k in range(3)]
        rchg += [abs(B[r][k] / B[r][k + 1] - A[r][k] / A[r][k + 1]) for k in range(2)]
    return {"A": A, "B": B, "変化": chg, "比の変化": rchg}


def part_a():
    time_phase_table((("T2 そのまま：N = 64・a = 0・m0 = 148", 0.0, 64 / 148.0, 37), ("N = 64・a = 0.142・m0 = 151", 0.137 / 8 * 8, 64 / 151.0, 38)))
    for N in (32, 64):
        R = scan(N)
        cnt = {f: {r: {} for r in REG} for f in FORMS}
        for (n_, ra, a, m0, f, n0), wd in R.items():
            for r in REG:
                cnt[f][r][wd[r][0]] = cnt[f][r].get(wd[r][0], 0) + 1
        for f in FORMS:
            print("(A) N = %d・%s：%s" % (N, f, " ｜ ".join("%s %s" % (r, "・".join("%s %d" % kv for kv in sorted(cnt[f][r].items()))) for r in REG)))
            own = R[(N, 1000.0, 0.0, 148, f, 37)]
            print("      T2 そのまま（a = 0・m0 = 148）：%s" % " ｜ ".join("%s %s（最大の差 %s）" % (r, own[r][0], "・".join("%.2e" % x for x in own[r][1])) for r in REG))
        nall = len(A_LIST) * len(M0_LIST)
        h2 = all(cnt["LIN"][r].get("LINEAR", 0) >= 17 for r in ("重い相の内部", "帯"))
        print("    N = %d：H2（LIN が LINEAR：重い相の内部 %d/%d、帯 %d/%d）%s" % (N, cnt["LIN"]["重い相の内部"].get("LINEAR", 0), nall, cnt["LIN"]["帯"].get("LINEAR", 0), nall, "当たり" if h2 else "外れ"))
        if N == 64:
            h4 = all(cnt["F"][r].get("QUADRATIC", 0) <= 1 for r in ("重い相の内部", "帯"))
            print("    N = 64：H4（F が QUADRATIC：重い相の内部 %d/%d、帯 %d/%d）%s" % (cnt["F"]["重い相の内部"].get("QUADRATIC", 0), nall, cnt["F"]["帯"].get("QUADRATIC", 0), nall, "当たり" if h4 else "外れ"))
        sys.stdout.flush()


def part_b():
    time_phase_table((("N = 64・t = T", 0.0, 64 / 148.0, 148), ("N = 64・t = T + τ_0", 0.0, 64 / 148.0, 149), ("N = 128・t = T", 0.0, 128 / 148.0, 148), ("N = 128・t = T + 3 τ_0", 0.0, 128 / 148.0, 151)))
    hit = True
    for N, nb, lim in ((64, 149, 0.25), (128, 151, 0.15)):
        s = shift_change(N, 148, 148, nb)
        for r in s["A"]:
            print("(B) N = %d・%s：t = T の最大の差 %s、ずらした時刻 %s" % (N, r, "・".join("%.3e" % x for x in s["A"][r]), "・".join("%.3e" % x for x in s["B"][r])))
        print("    N = %d：差の変化の最大 %.3f（線 %.2f）、比の変化の最大 %.3f（線 0.25）" % (N, max(s["変化"]), lim, max(s["比の変化"])))
        hit &= max(s["変化"]) <= lim and max(s["比の変化"]) <= 0.25
    print("    H5 読む時刻をずらした時の影響：%s" % ("当たり" if hit else "外れ"))


def _job_c(args):
    xs, reg, dt0 = series(args)
    return args, {r: [x[reg[r]] for x in xs] for r in REG}, dt0


def part_c():
    """切り分け G1 と、読み方の替え方の記録（見込みは G1 だけ）：最大のノルム／2 乗平均、配置ごと／位置 9 通りを束ねる。"""
    for N in (32, 64):
        forms = ("LINa", "KA1", "S0", "F")
        jobs = [(N, 1000.0, a, m0, f, int(round(m0 / 4))) for a in A_LIST for m0 in M0_LIST for f in forms]
        with Pool(9) as pool:
            R = pool.map(_job_c, jobs)
        for f in forms:
            line = []
            for kind in ("max", "L2"):
                cnt = {r: {} for r in REG}
                for args, fr, dt0 in R:
                    if args[4] != f:
                        continue
                    for r in REG:
                        w = DC.grid_word(fr[r], dt0, 0.0, None, kind)[0] if len(fr[r][0]) >= 2 else "領域が小さい"
                        cnt[r][w] = cnt[r].get(w, 0) + 1
                line.append("%s：%s" % ("最大" if kind == "max" else "2 乗平均", " ｜ ".join("%s %s" % (r, "・".join("%s %d" % kv for kv in sorted(cnt[r].items()))) for r in REG)))
                if f == "LINa" and kind == "max" and N == 64:
                    g1 = all(cnt[r].get("LINEAR", 0) >= 17 for r in ("重い相の内部", "帯"))
            bund = []
            for m0 in M0_LIST:
                for kind in ("max", "L2"):
                    ws = []
                    for r in REG:
                        stack = [np.concatenate([fr[r][k] for args, fr, dt0 in R if args[4] == f and args[3] == m0]) for k in range(4)]
                        ws.append(DC.grid_word(stack, T_PER / m0, 0.0, None, kind)[0])
                    bund.append("m0 = %d・%s：%s" % (m0, "最大" if kind == "max" else "2 乗平均", "・".join(ws)))
            print("(C) N = %d・%s（配置ごと、18 配置）%s" % (N, f, " ‖ ".join(line)))
            print("      位置 9 通りを束ねた語（重い相の内部・帯・軽い相の内部）：%s" % " ｜ ".join(bund))
        if N == 64:
            print("    G1 切り分け（N = 64・LINa・最大のノルム）：%s" % ("当たり" if g1 else "外れ"))
        sys.stdout.flush()


def part_d():
    """記録だけ（見込みなし）：N = 64 の 18 配置での、逐次の差の比 ρ_0 = d_0/d_1・ρ = d_1/d_2 の範囲（最大のノルムと 2 乗平均）。語を、比の帯で決める形の材料。"""
    N = 64
    forms = ("LINa", "KA1", "S0", "F")
    jobs = [(N, 1000.0, a, m0, f, int(round(m0 / 4))) for a in A_LIST for m0 in M0_LIST for f in forms]
    with Pool(9) as pool:
        R = pool.map(_job_c, jobs)
    for f in forms:
        for kind in ("max", "L2"):
            out = []
            for r in ("重い相の内部", "帯"):
                rho = []
                for args, fr, dt0 in R:
                    if args[4] != f:
                        continue
                    d = [DC.norm(fr[r][k] - fr[r][k + 1], None, kind) for k in range(3)]
                    rho.append((d[0] / d[1], d[1] / d[2]))
                a = np.array(rho)
                out.append("%s ρ_0 %.2f〜%.2f（中央 %.2f）、ρ %.2f〜%.2f（中央 %.2f）" % (r, a[:, 0].min(), a[:, 0].max(), np.median(a[:, 0]), a[:, 1].min(), a[:, 1].max(), np.median(a[:, 1])))
            print("(D) N = 64・%s・%s：%s" % (f, "最大" if kind == "max" else "2 乗平均", " ｜ ".join(out)))


def main():
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "A"
    {"A": part_a, "B": part_b, "C": part_c, "D": part_d}[part]()


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
