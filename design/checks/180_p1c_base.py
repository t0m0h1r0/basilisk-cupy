"""design/180（7 本目）：P1b の運ぶ値の土台 ũ の定義の直し（F の指示 2026-12-02、行 G2a。C の診断〔#472〕：ũ_b は、輸送が要求する圧力を
入れていない）。単相・2 次元・周期の小さい模型（Taylor–Green。圧力の勾配が移流と釣り合う厳密解）。**形・予測は、流す前に、このコミットに
固定して push する。**

模型  [0, 2π)²、固定 MAC（2 次の差分、FFT の厳密な射影）、N = 64、ν = 0.05、T = 0.5。S1 の段の列：
   P ：U^h = Proj Helm_{τ/2}^{-1} (uⁿ + (τ/2) a_T(uⁿ))     （a_T は、輸送の τ → 0 の率。連成の半ステップ。周期では Helm と Proj は交換する）
   T ：u⋆ = uⁿ − τ div( Û ⊗ ĉ )。Û は U^h の面の値（2 点の平均：制御体積の流束の発散が離散で 0）。ĉ は、土台 ũ を、面から
        U^h で半ステップ戻った点で読んだ値（3 次のスプライン。自分の向き・横の向きの移流の半ステップ〔T1・T2〕を、分けずに入れる）
   C ：a = (u⋆ − uⁿ)/τ を一定の外力にした SDIRK2（粘性は陰的、各段で射影）
  土台 ũ の 4 通り（密度は一様なので、P1 の形の m⁰/m² は 1）
   un   ũ = uⁿ                                             （K-A にあたる：T3 が全部抜ける）
   b    ũ_b = Proj Helm_{τ/2}^{-1} uⁿ                      （P1b：輸送の率を入れない連成の半ステップ）
   c    ũ_c = U^h − (τ/2) a_T(uⁿ)                          （C の診断の形：予測の段の解から、輸送の率だけを引く）
   d    ũ_d = ũ_b − (τ/2) G (p_P − p_b) = ũ_b − (τ/2)(I − Proj) a_T(uⁿ)   （候補 B：ũ_b に、輸送が要求する圧力の勾配の半ステップを足す。
        予測の段と ũ_b の段の圧力の差だけを使い、生の輸送の率を使わない）
  式：ũ_c = ũ_d + (τ/2)(Helm^{-1} − I) Proj a_T（差は O(τ² ν)）。
読み  時間の誤差は、同じ格子の、Δt と Δt/2 の解の差の最大（ステップ数 32・64・128・256 → 差 3 つ → 比 2 つ）。
予測（固定）
  (D0) 道具：初めの場の離散の発散が丸め。4 通りとも、各ステップの後の発散が 1e-10 以下。
  (D1) un：比が 2 つとも [1.7, 2.4]（時間 1 次）（中〜強）
  (D2) b ：比が 2 つとも [1.7, 2.4]（時間 1 次：圧力の半ステップが抜ける）（中：C の診断）
  (D3) c ：比が 2 つとも [3.5, 4.5]（時間 2 次）（中）
  (D4) d ：比が 2 つとも [3.5, 4.5]（時間 2 次）（中）
  (D5) 記録：c と d の解の差の最大（ステップ数 64・128）と、その比（O(τ²) なら約 4）。厳密解との差（4 通り、ステップ数 256）。
  読み（固定）：(D2) が当たり、(D4) が当たり →「ũ_b の 1 次は、輸送が要求する圧力の半ステップが抜けていたため。ũ_d で 2 次に戻る（単相・この模型）」。
      (D2) が外れ（b が 2 次）→「この模型では ũ_b の落としが出ない：C の診断と合わない」。(D4) が外れ →「ũ_d では戻らない」。最初の実行の記録（消さない）  (D0)・(D1)・(D2) 当たり（un：比 2.00・2.00、b：1.99・2.00。Δt の差は 8.5e-4・4.3e-4・2.1e-4 で、un と b はほぼ同じ）。
    **(D3)・(D4) は外れ**：c・d の Δt の差は 2.78e-6・1.15e-6・5.2e-7（un・b の約 1/300）だが、比は 2.42・2.20 で、線 [3.5, 4.5] の外。
    固定した読みの語は「ũ_d では戻らない」。(D5)：c と d の解の差 2.2e-11・1.4e-12。
    D の反省：読みを「比が 4 の近く」だけで置き、Δt に比例する成分が格子とともに減る型（hΔt 型）の場合を、語に入れていなかった。
2 つ目の確かめ（流す前に固定。最初の実行の語は変えない）  同じ 4 通りを N = 64・128 で流し、Δt に比例する成分の型を、`319_dt_coefficient.classify`
    （design/319 の 19.1 節：V-5b の本と同じ読み）で読む（全ての制御体積、u 成分、最大のノルムと L2。Δt₀ = T/32 から 4 本）。
    予測：(E1) un・b は (b) Δt 型（中〜強）。(E2) c・d は (0) か (a) hΔt 型（中：最初の実行で、Δt の差が 1/300 になり、残りが小さい）。
    読み（固定）：(E1)・(E2) とも当たり →「ũ_b の Δt 型は、輸送が要求する圧力の半ステップが抜けていたため。ũ_c・ũ_d では、Δt に比例する成分は
        格子とともに減る型になる（単相・この模型）」。c・d が (b) →「ũ_c・ũ_d でも Δt 型が残る」。それ以外（定まらない・確かめられない）→ 書かない。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

N, NU, T = 64, 0.05, 0.5
H = 2 * np.pi / N
GAM = 1.0 - 1.0 / np.sqrt(2.0)
KX = np.fft.fftfreq(N, 1.0 / N)
SX = (4.0 / H ** 2) * (np.sin(KX[:, None] * H / 2) ** 2 + np.sin(KX[None, :] * H / 2) ** 2)      # -symbol of the 5-point Laplacian
SX0 = SX.copy()
SX0[0, 0] = 1.0


def div(u, v):
    return (np.roll(u, -1, 0) - u) / H + (np.roll(v, -1, 1) - v) / H


def proj(u, v):
    phi = np.real(np.fft.ifft2(-np.fft.fft2(div(u, v)) / SX0))
    return u - (phi - np.roll(phi, 1, 0)) / H, v - (phi - np.roll(phi, 1, 1)) / H


def helm(u, v, a):
    f = 1.0 + a * NU * SX
    return np.real(np.fft.ifft2(np.fft.fft2(u) / f)), np.real(np.fft.ifft2(np.fft.fft2(v) / f))


def sample(f, ox, oy, x, y):
    return map_coordinates(f, [x / H - ox, y / H - oy], order=3, mode="grid-wrap")


I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")


def transport_rate(Uh, Vh, bu, bv, tau):
    """div(U_face x carried), carried = the base (bu, bv) read at the point traced back by tau / 2 with (Uh, Vh)."""
    out = []
    for comp, (ox, oy) in (("u", (0.0, 0.5)), ("v", (0.5, 0.0))):
        base = bu if comp == "u" else bv
        xc, yc = (I + ox) * H, (J + oy) * H
        xe, ye = xc + H / 2, yc                                 # east face of the control volume
        xn, yn = xc, yc + H / 2                                 # north face
        if comp == "u":
            Ue = 0.5 * (Uh + np.roll(Uh, -1, 0))                # advecting flux velocities: 2-point averages
            Vn = 0.5 * (np.roll(Vh, -1, 1) + np.roll(np.roll(Vh, -1, 1), 1, 0))
        else:
            Ue = 0.5 * (np.roll(Uh, -1, 0) + np.roll(np.roll(Uh, -1, 0), 1, 1))
            Vn = 0.5 * (Vh + np.roll(Vh, -1, 1))
        flux = []
        for (xf, yf, Fn) in ((xe, ye, Ue), (xn, yn, Vn)):
            ut, vt = sample(Uh, 0.0, 0.5, xf, yf), sample(Vh, 0.5, 0.0, xf, yf)
            c = sample(base, ox, oy, xf - 0.5 * tau * ut, yf - 0.5 * tau * vt)
            flux.append(Fn * c)
        out.append((flux[0] - np.roll(flux[0], 1, 0) + flux[1] - np.roll(flux[1], 1, 1)) / H)
    return out[0], out[1]


def step(u, v, tau, kind):
    au, av = transport_rate(u, v, u, v, 0.0)
    au, av = -au, -av                                          # a_T(u^n)
    Uh, Vh = proj(*helm(u + 0.5 * tau * au, v + 0.5 * tau * av, 0.5 * tau))
    if kind == "un":
        bu, bv = u, v
    elif kind == "c":
        bu, bv = Uh - 0.5 * tau * au, Vh - 0.5 * tau * av
    else:
        bu, bv = proj(*helm(u, v, 0.5 * tau))                  # ũ_b
        if kind == "d":
            pu, pv = proj(au, av)
            bu, bv = bu - 0.5 * tau * (au - pu), bv - 0.5 * tau * (av - pv)
    du, dv = transport_rate(Uh, Vh, bu, bv, tau)
    accu, accv = -du, -dv
    U1, V1 = proj(*helm(u + GAM * tau * accu, v + GAM * tau * accv, GAM * tau))
    k1u, k1v = (U1 - u) / (GAM * tau), (V1 - v) / (GAM * tau)
    return proj(*helm(u + (1 - GAM) * tau * k1u + GAM * tau * accu, v + (1 - GAM) * tau * k1v + GAM * tau * accv, GAM * tau))


def setgrid(n):
    global N, H, KX, SX, SX0, I, J
    N = n
    H = 2 * np.pi / N
    KX = np.fft.fftfreq(N, 1.0 / N)
    SX = (4.0 / H ** 2) * (np.sin(KX[:, None] * H / 2) ** 2 + np.sin(KX[None, :] * H / 2) ** 2)
    SX0 = SX.copy()
    SX0[0, 0] = 1.0
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")


def second():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("dc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "319_dt_coefficient.py"))
    DC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DC)
    out = {}
    for kind in ("un", "b", "c", "d"):
        fields = {}
        for n in (64, 128):
            setgrid(n)
            fields[n] = [run(s, kind)[0].ravel() for s in (32, 64, 128, 256)]
        fl = [DC.noise_floor(fields[n][3], fields[n][3]) for n in (64, 128)]
        w = []
        for norm in ("max", "L2"):
            c = DC.classify(fields[64], fields[128], T / 32, floors=fl, kind=norm)
            w.append(c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else "") + " a = %.3e・%.3e" % (c["info"][0]["a"], c["info"][1]["a"]))
        out[kind] = w
        print("   %-2s 最大：%s ｜ L2：%s" % (kind, w[0], w[1]), flush=True)
    setgrid(64)
    good = lambda x: x.startswith("(0)") or x.startswith("(a)")      # noqa: E731
    e1 = all(out[k][q].startswith("(b)") for k in ("un", "b") for q in (0, 1))
    e2 = all(good(out[k][q]) for k in ("c", "d") for q in (0, 1))
    print("(E1) %s  (E2) %s" % ("当たり" if e1 else "外れ", "当たり" if e2 else "外れ"))
    if e1 and e2:
        print("読み：ũ_b の Δt 型は、輸送が要求する圧力の半ステップが抜けていたため。ũ_c・ũ_d では、Δt に比例する成分は格子とともに減る型になる（単相・この模型）")
    elif any(out[k][q].startswith("(b)") for k in ("c", "d") for q in (0, 1)):
        print("読み：ũ_c・ũ_d でも Δt 型が残る")
    else:
        print("読み：書かない")


def run(steps, kind):
    x, y = I * H, J * H
    u, v = np.sin(x) * np.cos(y + H / 2), -np.cos(x + H / 2) * np.sin(y)
    d0 = float(np.abs(div(u, v)).max())
    tau = T / steps
    dmax = 0.0
    for _ in range(steps):
        u, v = step(u, v, tau, kind)
        dmax = max(dmax, float(np.abs(div(u, v)).max()))
    return u, v, d0, dmax


def main():
    x, y = I * H, J * H
    ex = np.sin(x) * np.cos(y + H / 2) * np.exp(-2 * NU * T)
    res, ok = {}, True
    dd = 0.0
    for kind in ("un", "b", "c", "d"):
        sols = {s: run(s, kind) for s in (32, 64, 128, 256)}
        dd = max(dd, max(v[3] for v in sols.values()), sols[32][2])
        e = [float(np.abs(sols[a][0] - sols[b][0]).max()) for a, b in ((32, 64), (64, 128), (128, 256))]
        res[kind] = (e, [e[0] / e[1], e[1] / e[2]], float(np.abs(sols[256][0] - ex).max()), sols)
    print("(D0) %s  発散の最大 %.1e" % ("当たり" if dd <= 1e-10 else "外れ", dd))
    lines = {"un": (1.7, 2.4), "b": (1.7, 2.4), "c": (3.5, 4.5), "d": (3.5, 4.5)}
    hit = {}
    for k, name in zip(("un", "b", "c", "d"), ("D1", "D2", "D3", "D4")):
        e, r, ee, _ = res[k]
        lo, hi = lines[k]
        hit[name] = all(lo <= q <= hi for q in r)
        print("(%s) %s  %-2s：Δt の差 %s、比 %.2f・%.2f、厳密解との差（256 ステップ）%.3e" % (
            name, "当たり" if hit[name] else "外れ", k, " ".join("%.3e" % q for q in e), r[0], r[1], ee), flush=True)
    dcd = [float(np.abs(res["c"][3][s][0] - res["d"][3][s][0]).max()) for s in (64, 128)]
    print("(D5) 記録：c と d の解の差（ステップ数 64・128）%.3e・%.3e、比 %.2f" % (dcd[0], dcd[1], dcd[0] / dcd[1]))
    if hit["D2"] and hit["D4"]:
        print("読み：ũ_b の 1 次は、輸送が要求する圧力の半ステップが抜けていたため。ũ_d で 2 次に戻る（単相・この模型）")
    elif not hit["D2"]:
        print("読み：この模型では ũ_b の落としが出ない：C の診断と合わない")
    else:
        print("読み：ũ_d では戻らない")


if __name__ == "__main__":
    import sys
    if "--second" in sys.argv:
        second()
    else:
        main()
