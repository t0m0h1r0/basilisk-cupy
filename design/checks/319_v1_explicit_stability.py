"""design/319 の 11.11 節：V-1 の陽の対照（K1b・K2b・K3b）の、線形の安定の条件（凍結係数、周期。記号の解析だけ。流れは解かない）。

右辺    輸送（運動量の流束の形、面の値は Fromm：上流の値 + 中心差分の勾配 × h/2）+ 陽の粘性（5 点）。射影は、周期の線形の解析では増幅率を変えない。
記号    z = −C_x g(θ_x) − C_y g(θ_y) − d (4 sin²(θ_x/2) + 4 sin²(θ_y/2))、  g(θ) = (1 − e^{−iθ}) + (e^{iθ} − e^{−iθ} − 1 + e^{−2iθ})/4
        C_x = |u| Δt/h、C_y = |v| Δt/h、d = ν Δt/h²。C_和 = C_x + C_y。
増幅率  Heun：1 + z + z²/2      SSPRK(3,2)：1/3 + (2/3)(1 + z/2)³      陽の Euler：1 + z      陽の Euler を Δt/2 で 2 回：(1 + z/2)²
        混ぜた形（K3b）：(1 − ε) × SSPRK(3,2) + ε ×（陽の Euler を Δt/2 で 2 回）

流れの最大の速さ（製造解の式から。測定の値は使わない）
  mix（周期、U = (1, 0.37)）：max(|u| + |v|) = 2.270（ν に依らない。t ≤ 0.5）
  E-6（箱）：max(|u| + |v|) = 6.122（t = 0.525、A = 1.5）

実行：python design/checks/319_v1_explicit_stability.py        （numpy。1 分以内）
"""

import numpy as np

TH = np.linspace(-np.pi, np.pi, 241)
TX, TY = np.meshgrid(TH, TH)


def g(t):
    return (1 - np.exp(-1j * t)) + 0.25 * (np.exp(1j * t) - np.exp(-1j * t) - 1 + np.exp(-2j * t))


GX, GY = g(TX), g(TY)
LL = 4 * np.sin(TX / 2) ** 2 + 4 * np.sin(TY / 2) ** 2
R = {
    "Heun": lambda z: 1 + z + z * z / 2,
    "SSPRK(3,2)": lambda z: 1 / 3 + 2 / 3 * (1 + z / 2) ** 3,
    "Euler": lambda z: 1 + z,
    "Euler×2": lambda z: (1 + z / 2) ** 2,
}
SPLITS = ((1.0, 0.0), (0.5, 0.5), (0.75, 0.25), (0.6, 0.4))
SPEED = {"C": 2.270, "D": 6.122}


def maxamp(fn, c_sum, d):
    return max(np.abs(fn(-c_sum * s[0] * GX - c_sum * s[1] * GY - d * LL)).max() for s in SPLITS)


def limit(kind, d):
    lo, hi = 0.0, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if maxamp(R[kind], mid, d) <= 1 + 1e-9 else (lo, mid)
    return lo


if __name__ == "__main__":
    print("1. C_和 の安定限界（d を固定）")
    for kind in ("Heun", "SSPRK(3,2)"):
        print("  %-11s " % kind + "  ".join("d = %.2f：%.3f" % (d, limit(kind, d)) for d in (0.0, 0.04, 0.08, 0.16, 0.32)))
    print("2. 11.6 節の陽の対照の全ての（配置・ν・格子・Δt）：最大の増幅率（1 を超える場合は、最後の時刻までの増幅の上界）")
    rows = [("C", 0.0, 0.5), ("C", 0.005, 0.5), ("D", 0.01, 1.0)]
    for cfg, nu, T in rows:
        dts = (512, 1024, 2048, 4096, 8192) if cfg == "C" else (1024, 2048, 4096, 8192, 16384)
        for n in (64, 128):
            for k in dts[:2]:
                dt = 1.0 / k
                c, d = SPEED[cfg] * dt * n, nu * dt * n * n
                cells = []
                for kind in ("Heun", "SSPRK(3,2)", "Euler", "Euler×2"):
                    a = maxamp(R[kind], c, d)
                    cells.append("%s %.4f%s" % (kind, a, "" if a <= 1 + 1e-9 else "（×1e%.0f）" % (np.log10(a) * T / dt)))
                for eps in (0.03,):
                    a = maxamp(lambda z: (1 - eps) * R["SSPRK(3,2)"](z) + eps * R["Euler×2"](z), c, d)
                    cells.append("混ぜる ε = %.2f %.4f%s" % (eps, a, "" if a <= 1 + 1e-9 else "（×1e%.1f）" % (np.log10(a) * T / dt)))
                print("  %s ν = %-5g N = %-3d Δt = 1/%-5d C_和 %.3f d %.3f C_和 + 4d %.2f | %s" % (cfg, nu, n, k, c, d, c + 4 * d, "  ".join(cells)))
