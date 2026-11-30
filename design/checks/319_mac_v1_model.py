"""design/319 の 10 節（V-1：単相の検証の設計）の、予測の数値の根拠：壁のある箱の非定常の Stokes の問題を、
固定 MAC（T = I、一様密度）の離散で、時間だけを変えて解く小さい線形の模型。ソルバーは動かさない。

  M q' = −K q − D^T λ + F(x, y) g(t),   D q = 0,   q(0) = 0      （K は 5 点のラプラシアンの形、4 辺が粘着壁）
  連成の SDIRK2（S1 の修正の 2 段と同じ形。γ = 1 − 1/√2）：各段で、粘性と拘束を一緒に解く
  分割の SDIRK2（各段を 1 回の分割：粘性 → 射影。前の段の圧力の力を持ち越す）

量：同じ格子で Δt だけを変えた、時刻 T の場の差 d(Δt) = q(Δt) − q(Δt/2)。比 r = |d(Δt)| / |d(Δt/2)|。
領域：壁の帯（壁から 2 セル以内の面）と、内部。ノルムは最大と二乗平均。

見込み（実行の前に書く。この模型の結果を、10 節の予測の数値にする）
  連成：帯でも内部でも r は 3.5〜4.3（硬さ ν Δt/h² = 0.3〜20 の全てで。SDIRK2 は段の次数 1 で、硬い場合も 2 次のはず）。
  分割：内部は 3.5〜4.3、帯は 3.5 未満に落ちる組がある（壁での分離の誤差）。

実行：python design/checks/319_mac_v1_model.py        （numpy。約 1 分）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_viscous", pathlib.Path(__file__).with_name("319_mac_viscous.py"))
_vs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vs)

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)


def setup(n, nu):
    g = _vs.Grid(n, False)
    h = g.h
    K = -g.laplacian() * h * h * nu
    m = np.full(g.nf, h * h)
    D = g.div() * h * h
    pos = np.zeros((g.nf, 2))
    for (i, j), k in g.iu.items():
        pos[k] = (i * h, (j + 0.5) * h)
    for (i, j), k in g.iv.items():
        pos[k] = ((i + 0.5) * h, j * h)
    x, y = pos[:, 0], pos[:, 1]
    nx = len(g.iu)
    F = np.zeros(g.nf)                                       # a smooth force that does not vanish at the walls and is not a gradient
    F[:nx] = (np.cos(np.pi * y[:nx]) + 0.5 * np.sin(2 * np.pi * x[:nx]) * y[:nx] + 0.3) * h * h
    F[nx:] = (np.sin(np.pi * x[nx:]) * (1.0 - 0.7 * y[nx:]) + 0.2 * x[nx:] ** 2) * h * h
    dist = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    return g, K, m, D, F, dist <= 2.0 * h + 1e-12


def run(n, nu, steps, T=0.5, omega=6.0, split=False):
    g, K, m, D, F, band = setup(n, nu)
    nf, nc = g.nf, n * n
    dt = T / steps
    tau = GAMMA * dt
    A = np.diag(m) / tau + K
    pin = np.zeros(nc)
    pin[0] = 1.0
    Z = np.zeros
    gt = lambda t: np.sin(omega * t) + 0.5 * t                # noqa: E731
    if not split:
        big = np.block([[A, D.T, Z((nf, 1))], [D, Z((nc, nc)), pin[:, None]], [Z((1, nf)), pin[None, :], Z((1, 1))]])
        binv = np.linalg.inv(big)

        def stage(base, t):
            return (binv[:nf, :nf] @ (m * base / tau + F * gt(t)))
    else:
        Ainv = np.linalg.inv(A)
        proj = np.block([[np.diag(m), D.T, Z((nf, 1))], [D, Z((nc, nc)), pin[:, None]], [Z((1, nf)), pin[None, :], Z((1, 1))]])
        pinv = np.linalg.inv(proj)
        store = [np.zeros(nf)]

        def stage(base, t):
            gf = store[0]
            u3 = Ainv @ (m * base / tau + F * gt(t) - gf) + tau * gf / m
            sol = pinv[:, :nf] @ (m * u3)
            store[0] = D.T @ sol[nf:nf + nc] / tau
            return sol[:nf]
    q = np.zeros(nf)
    for s in range(steps):
        t = s * dt
        U1 = stage(q, t + tau)
        k1 = (U1 - q) / tau
        q = stage(q + (1.0 - GAMMA) * dt * k1, t + dt)
    return q, band


if __name__ == "__main__":
    steps = (8, 16, 32, 64, 128)
    print("時刻 T = 0.5 の場の差の比 r（Δt = T/8 → T/128 の 4 つの差から 3 つの比）。硬さは ν Δt/h² の、最大の Δt での値")
    for n in (16, 32):
        for nu in (0.01, 0.1, 1.0):
            for split in (False, True):
                qs = [run(n, nu, s, split=split) for s in steps]
                band = qs[0][1]
                d = [qs[k][0] - qs[k + 1][0] for k in range(len(steps) - 1)]
                out = []
                for mask, name in ((band, "帯"), (~band, "内部")):
                    mx = [np.abs(x[mask]).max() for x in d]
                    rms = [np.sqrt((x[mask] ** 2).mean()) for x in d]
                    out.append("%s 最大 %s  二乗平均 %s" % (name, " ".join("%.2f" % (mx[k] / mx[k + 1]) for k in range(3)),
                                                         " ".join("%.2f" % (rms[k] / rms[k + 1]) for k in range(3))))
                print("N = %-3d ν = %-5g 硬さ %-7.2f %s：%s ｜ %s" % (n, nu, nu * (0.5 / 8) * n * n, "分割" if split else "連成", out[0], out[1]))
    print("ok")
