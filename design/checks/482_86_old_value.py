"""#482 順 86：界面が面を通るステップの、衝撃の項が 0 になる為の「古い値」の条件 ―― 条件（代数）と、その値が、コードの既にある量（高さ関数の列の高さ）に在る事の確かめ。
門つき（`_template.entry5`）。**試作・ライブラリのコードは、読む・呼ぶだけ。新しい方式の候補は出さない（条件まで）。未監修。**

読んだコード（条件の分岐を 1 行ずつ）
  `prototypes/mac_v3/gravity.py`：`phi_bar` 105〜111 行（新しい方だけが値を持つセルは、新しい値：43.0 節）、`interface_potential` 52〜65 行（`H.position` の値。`NODATA` は NaN に）。
  `basilisk_cupy/interface/heights.py`：`position` 192〜217 行（200〜206 行：列の高さ `hh` から位置を作る。**分岐：`|hh| > 1` は値なし**。217 行：**`interfacial` でないセルは値なし**）、
    `heights` 103〜117 行・`_column_propagation` 120〜148 行（高さは、列に沿って ± 2 セルまで伝わる：界面のセルでないセルにも、列の高さは在る）、`height` 23〜24 行。

式（本文は #518 の 48 節）
  43.1 節の恒等式：`w₁ = w₁|_{θ=½} − (s_n y²/2) w_h`。切った列で、新しい混ざったセルの古い値として `ψ̃_i` を使うと、その列の力は `½(ψ¹_i + ψ̃_i)`。
    衝撃は `−(τ/2) Σ_i χ_i c_i (ψ̃_i − ψ⁰_i) / Σ c_i²` の形：**0 になる必要十分条件は、切った列の全てで `ψ̃_i = ψ⁰_i`（その列の、古い時刻の界面の位置での値）**。
  重力（`ψ = Φ_Γ`）：`ψ⁰_i` は、古い時刻の列の高さから決まる。高さ関数は列の量なので、新しく混ざるセル（古い時刻は純セル）にも、古い時刻の列の高さは在る（`interfacial` の条件で、値なしにされているだけ）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：`interfacial` の条件を外した高さ関数の位置が、条件つきの `interface_potential` の値と、値の在るセルで 1e-12 で同じ（古い・新しいの両方の配置）。
    (S1 感度) 切った列の新しい混ざったセルで、古い時刻の（条件を外した）値と、新しい時刻の値の差が `|η¹ − η⁰|` の [0.99, 1.01] 倍：古い値と新しい値を見分ける。
  `--read`：見込みは PRED。

実行の記録（コミット d94c816。`--tools`・`--read`・`--ack` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 差 0.0e+00 ｜ (S1 感度) 1.0000・1.0000
  `--read`（見込み 1 本、当たり）：列 3・列 12（新しい混ざったセル j = 9）：古い時刻の、条件を外した位置 − η⁰ = 0.0e+00 h、条件つきの値は値なし、f⁰ = 0.000、f¹ = 0.007
"""

from __future__ import annotations

import importlib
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


M73 = _load("m73_for86", "482_73_force_linearisation.py")

TOOLS = {
    "T1": {"長さ": "該当しない：1 つの配置での関数の値"},
    "S1 感度": {"長さ": "該当しない：1 つの配置での関数の値（ずれは 0.25h cos：切る列で 0.05h 程度）"},
}

PRED = {
    "H1 新しく混ざるセルの「古い値」は、高さ関数の列の高さとして、既に在る": {
        "線": "重力（Φ = y）、N = 16、`η⁰ = (j₀ + 0.9)h + 0.3h cos`、`η¹ = η⁰ + 0.25h cos`（35.3 節の F3 と同じ配置：16 列のうち 2 列が面を切る）："
              "切った列の、新しい混ざったセルで、古い時刻の配置の「`interfacial` の条件を外した高さ関数の位置」が、その列の古い界面の高さ `η⁰_i` と 1e-10 以内（h の単位で）",
        "見積もり": "高さ関数は、列に沿って ± 2 セルまで伝わる（`_column_propagation`）。新しい混ざったセルは、古い界面のセルのすぐ上で、列の高さ `hh` は −1 と −0.5 の間：`|hh| ≤ 1` の条件の中",
        "感度": "S1 感度",
        "時刻": "面の上でない例（古い界面はセルの中の位置 0.9 ± 0.3）。界面がちょうど面の上の配置は作らない",
        "退化": "切った列が 0 なら外れ（確かめる物が無い）",
    },
}


def unmasked_position(g, f):
    """`heights.position` の y の軸の高さだけを使い、`interfacial` の条件を外した `Φ = y` の界面の位置（`|hh| > 1` は NaN）。"""
    H = importlib.import_module("basilisk_cupy.interface.heights")
    from prototypes.mac_v3.gravity import _lib
    grid, bc = _lib(g)
    c = np.clip(f, 0.0, 1.0)
    hs = H.heights(c, bc)
    hh = np.asarray(H.height(hs[1], np), float)
    x, y = (np.asarray(a) for a in grid.meshgrid())
    pos = y + hh * float(grid.h[0])
    return np.where(np.abs(hh) > 1.0, np.nan, pos)


def setup():
    from prototypes.mac_v3.gravity import interface_potential
    g, dn, e0, e1, f0, f1, Fu, Fv, rule, cross = M73.event_forces()
    return g, e0, e1, f0, f1, cross, interface_potential


def tools():
    ok = {}
    g, e0, e1, f0, f1, cross, ip = setup()
    w1 = 0.0
    for f in (f0, f1):
        m = ip(g, f, M73.GV, "hf")
        u = unmasked_position(g, f)
        sel = np.isfinite(m)
        w1 = max(w1, float(np.abs(m[sel] - u[sel]).max()))
    ok["T1"] = w1 <= 1e-12
    print("(T1) 条件を外した位置と、`interface_potential` の値（値の在るセル）の差 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    h = g.h
    u0, m1 = unmasked_position(g, f0), ip(g, f1, M73.GV, "hf")
    rat = []
    for i in np.where(cross)[0]:
        j = int(math.floor(e1[i] / h))
        rat.append(abs(m1[i, j] - u0[i, j]) / abs(e1[i] - e0[i]))
    ok["S1 感度"] = len(rat) > 0 and all(0.99 <= r <= 1.01 for r in rat)
    print("(S1 感度) 切った列の新しいセルで、（新しい値 − 古い値）÷ |η¹ − η⁰|：%s  %s" % ("・".join("%.4f" % r for r in rat), "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    g, e0, e1, f0, f1, cross, ip = setup()
    h = g.h
    u0 = unmasked_position(g, f0)
    m0 = ip(g, f0, M73.GV, "hf")
    dev, masked = [], []
    for i in np.where(cross)[0]:
        j = int(math.floor(e1[i] / h))
        dev.append(abs(u0[i, j] - e0[i]) / h)
        masked.append(bool(np.isnan(m0[i, j])))
        print("    列 %d：新しい混ざったセル j = %d。古い時刻の、条件を外した位置 − η⁰ = %.1e h ｜ 条件つきの値は %s ｜ f⁰ = %.3f、f¹ = %.3f"
              % (i, j, dev[-1], "値なし" if masked[-1] else "在る", f0[i, j], f1[i, j]))
    hit = len(dev) > 0 and all(np.isfinite(d) and d <= 1e-10 for d in dev)
    out = {"H1 新しく混ざるセルの「古い値」は、高さ関数の列の高さとして、既に在る": hit}
    print("(H1)  %s" % ("当たり" if hit else "外れ"))
    return out


if __name__ == "__main__":
    entry5(tools, main, {}, PRED, TOOLS, __file__)
