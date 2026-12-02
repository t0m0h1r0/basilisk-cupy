"""#482 順 18（コンパクトな作用素の求解の算法。GPU 向け、算法の水準）の自己点検：帯行列の求解を、打ち切った逆行列の「広い陽的な式」に替えた時の誤差。
小さい行列の計算だけ（ソルバーは動かさない。GPU も使わない）。

対象  G1 の壁つきの閉じ方の A（`268_g1_compact_selection.build`、S-acc。内部は 5 重対角 (−17, 308, 5178, 308, −17)/5760、壁の側の 6 行は閉じ方、壁の頂点は単位行列の行）。
      T = A⁻¹ を掛ける演算（発散 D = H_c⁻¹ΔT、圧力の式の K⁻¹ = T M⁻¹ Tᵀ の中）を、次の形に替える：
        内部の頂点：対称な 2w + 1 点の式（T の内部の行を w で打ち切った物）。
        壁から E = 6 + w 行までの頂点：端の表（T の行の、列 0 .. r + w まで）。右の壁は鏡像。
      表は、**別の大きさの参照の行列（N_ref = 128）**から 1 回だけ作り、別の N（96・200・333）の線に使う（端の形ごとに 1 つの表、という算法の確かめ）。
読む量  誤差 e(w) = max|T_w u − T u| / max|u|（u は乱数。T u は密な求解）。減り方 ρ = |T の内部の行の、隣り合う成分の比|。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) T の内部の行の、遠い成分の比（k = 10 → 11）が、特性方程式 −17z⁴ + 308z³ + 5178z² + 308z − 17 = 0 の、絶対値が 1 より小さい根の最大の絶対値と一致（相対 1e-4）。
         〔最初の版は k = 4 → 8 の比を相対 1e-6 で比べて外れた（0.09453674 と 0.09469063）：絶対値の小さい方の根の成分が近い所に混ざる。道具の行の作りの誤りで、見込みの固定の前に直した。〕
    (T2) w を打ち切らない（w = N）時、表の式が T u を丸めで再現（表の添字の確かめ。1e-12）。
    (T3) 読む行の全ての組が有限の値で通る（値は出さない）。
  2 段目（見込みを固定してから。引数なし）：w = 4・6・8・12・16、N = 96・200・333 の e(w)。

1 段目の記録（`--tools`）：(T1) 0.09468851 と 0.09469063（根は 28.74・−10.56・−0.0947・0.0348）：当たり（最初の版は外れ：上の〔 〕）。(T2) 3.8e-16。(T3) 有限。

2 段目の見込み（道具の行のコミット `2529a74` の後、実行の前に固定）
  (K1) e(w) ≤ max(10 ρ^w, 1e-13)（ρ = 0.0947）。w = 4・6・8・12・16、N = 96・200・333 の全て（中：打ち切った成分の和は ρ^w の程度。端の表は、参照の N = 128 の物を別の N に使える）。
  (K2) w = 16 で e ≤ 1e-13（中）。
  外れが教えること：小さい w で外れ → 定数が 10 より大きい（値を記録して費用の式を直す）。N によって外れ → 端の表を別の N に使えない（端の行の範囲 E = 6 + w が足りない）。

2 段目の結果（固定 `0a7bc09`）：**(K1)・(K2) 外れ**。e(w) = 3.0e-02・1.8e-03・1.9e-05・1.2e-09・2.1e-13（N = 96。w = 4・6・8・12・16）で、線 10ρ^w の 40〜500 倍。
  w を 4 増やすごとの減り方は ρ⁴ の程度（見込みどおり）だが、定数が大きい。
切り分け（見込み無し）：誤差の最大は、壁の側の閉じ方の行（行 0〜6）。これらの行の T の成分は、閉じ方の塊の幅（列 0〜8）の中では減らず（1e-2 の程度）、
  列 9 から先で ρ ずつ減る。表を「列 0 .. r + w」で切ったので、塊の中の成分を落としていた（算法の作りの誤り：D の見込みは、対角からの一様な減りを仮定していた）。
  行 7 以降と内部の行の誤差は、w = 4・8・12 で 8.5e-06・7.5e-10・6.3e-14（線の内）。

3 段目（`--second`。見込みは実行の前に固定）：端の表の行を「列 0 .. max(r, 8) + w」に直す（壁の側の行は、塊の幅 + w まで持つ）。ほかは同じ。
  (K1') e(w) ≤ max(10 ρ^w, 1e-13)。w = 4・6・8・12・16、N = 96・200・333 の全て（中）。 (K2') w = 16 で e ≤ 1e-13（中）。
  外れが教えること：(K1') 外れ → 塊の幅のほかにも、減らない成分がある（どの行かを記録）。

3 段目の結果（固定 `20ed9f9`）：**(K1')・(K2') 当たり**。e(w) = 1.01e-05・9.49e-08・7.30e-10・6.68e-14・5.85e-16（N = 96。200・333 も同じ桁）。e ≈ 0.13 ρ^w。
"""

from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("cs", os.path.join(_here, "268_g1_compact_selection.py"))
CS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CS)
SOL = CS.select(CS.C6.hc_block(5), "acc")
NREF, REND = 128, 6


def exact_T(n):
    return np.linalg.inv(CS.build(n, SOL)["A"])


BLOCK = 8                                                      # 閉じ方の塊の最後の列（NCOL − 1）


def tables(w, nref=NREF, block=0):
    """block = 0：最初の版（列 0 .. r + w）。block = 8：直した版（列 0 .. max(r, 8) + w）。"""
    T = exact_T(nref)
    mid = nref // 2
    stencil = T[mid, mid - w:mid + w + 1].copy()               # 内部の行（対称）
    E = REND + w
    end = [T[r, :max(r, block) + w + 1].copy() for r in range(E + 1)]
    return stencil, end


def apply_trunc(u, w, tab):
    stencil, end = tab
    n = u.size - 1
    E = len(end) - 1
    out = np.zeros_like(u)
    for r in range(n + 1):
        if r <= E:
            out[r] = end[r] @ u[:end[r].size]
        elif n - r <= E:
            q = n - r
            out[r] = end[q] @ u[n - np.arange(end[q].size)]
        else:
            out[r] = stencil @ u[r - w:r + w + 1]
    return out


def decay():
    T = exact_T(NREF)
    row = np.abs(T[NREF // 2, NREF // 2:NREF // 2 + 12])
    roots = np.roots([-17.0, 308.0, 5178.0, 308.0, -17.0])
    rho_root = float(max(abs(z) for z in roots if abs(z) < 1.0))
    return float(row[11] / row[10]), rho_root, row            # 遠い成分の比（2 つ目の根の混ざりが消える所）


def tools():
    ok = {}
    rho, rho_root, row = decay()
    ok["T1"] = abs(rho - rho_root) / rho_root <= 1e-4
    print("(T1) 減り方：行の成分の比 %.8f、特性方程式の根 %.8f  %s" % (rho, rho_root, "当たり" if ok["T1"] else "外れ"))
    n = 64
    rng = np.random.default_rng(0)
    u = rng.standard_normal(n + 1)
    T = np.linalg.inv(CS.build(n, SOL)["A"])
    full = (T[n // 2, :].copy(), None)
    # w を打ち切らない場合：端の表を、その行列そのものの全ての行にする（添字の確かめ）
    wbig = n
    end = [np.concatenate([T[r, :], np.zeros(max(0, r + wbig + 1 - (n + 1)))])[:r + wbig + 1] for r in range(n // 2 + 1)]
    out = np.zeros(n + 1)
    for r in range(n + 1):
        q = r if r <= n // 2 else n - r
        cols = np.arange(q + wbig + 1)
        cols = cols[cols <= n]
        vals = end[q][:cols.size]
        out[r] = vals @ (u[cols] if r <= n // 2 else u[n - cols])
    e2 = float(np.abs(out - T @ u).max() / np.abs(u).max())
    ok["T2"] = e2 <= 1e-12
    print("(T2) 打ち切らない時の再現 %.1e  %s" % (e2, "当たり" if ok["T2"] else "外れ"))
    fin = True
    for w in (4, 6, 8, 12, 16):
        tab = tables(w)
        for n in (96, 200, 333):
            fin &= bool(np.isfinite(apply_trunc(np.random.default_rng(1).standard_normal(n + 1), w, tab)).all())
    ok["T3"] = fin
    print("(T3) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))


def main(block=0):
    rho, rho_root, _ = decay()
    hit = {"K1": True, "K2": True}
    print("減り方 ρ = %.5f（1 セルあたり）。端の表の列：0 .. max(r, %d) + w" % (rho_root, block))
    for w in (4, 6, 8, 12, 16):
        tab = tables(w, block=block)
        es = []
        for n in (96, 200, 333):
            u = np.random.default_rng(n).standard_normal(n + 1)
            T = exact_T(n)
            es.append(float(np.abs(apply_trunc(u, w, tab) - T @ u).max() / np.abs(u).max()))
        line = max(10.0 * rho_root ** w, 1e-13)
        hit["K1"] &= all(e <= line for e in es)
        if w == 16:
            hit["K2"] = all(e <= 1e-13 for e in es)
        print("  w = %2d：e = %s（線 10ρ^w = %.1e）  1 点あたりの積の数 %d" % (w, "・".join("%.2e" % e for e in es), 10.0 * rho_root ** w, 2 * w + 1))
    print("まとめ：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--second" in sys.argv:
        main(block=BLOCK)
    else:
        main()
