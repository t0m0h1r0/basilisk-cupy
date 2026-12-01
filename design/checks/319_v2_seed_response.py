"""design/319 の 12 節（V-2、W4）：体積率の種に対する、x の一様性の応答の大きさ（線形の模型。ソルバーは動かさない）。
目的：W4 の読みの前提（種つきの本の最初の区間の最大 m_1 が、雑音の水準 n0 の 30 倍以上）が、粘度比 1・N = 64 で満たされなかった
（PR #381 の記述。値は、監修・品質保証の確認の前なので、ここでは使わない）ことの、原因の仮説を、模型の側から先に書く。

仮説 (H1)  粘度比 1 では、定常の基底のまわりで、体積率の擾乱から運動量への帰還は無い（`319_v2_linear_coupled.py` の (L1)：δK = 0、
           質量の擾乱は基底の加速度に掛かり、定常では 0）。応答は、**静止からの立ち上がりの間の、基底の加速度 a_b(t) × δρ** だけから
           生じる。種は行 j0 の体積率に入れるので、質量の擾乱は s h に比例し、**応答の係数 c = (x の一様性の最大) ÷ 種 は、
           格子を細かくすると小さくなる**。種は s1 = 100 n0（流し直しで 10 倍）なので、読みの前提 m_1 ≥ 30 n0 は c ≥ 0.3（0.03）にあたる。

模型       `319_v2_linear_coupled.step_matrix`（連成の段の線形化）を、ステップごとに、**その時刻の基底**で作る：
           基底は、同じ離散の、静止からの立ち上がり（後退 Euler：ρ (U^{n+1} − U^n)/Δt = −A U^{n+1} + F）。
           ステップ n の行列は、基底の速度 U^{n+1} と、加速度 a^n = (U^{n+1} − U^n)/Δt（行 j0 の値）で作る（基底は、ステップの中で凍結）。
           初期値は δf = 1（モード m の振幅）、δu = δv = 0。応答 c(t) = max(max_j |δu_j|, max_j |δv_j|)、c_1 = max_{t ≤ 1} c(t)。
           モードは m = 8（試作の種と同じ）。Δt N = 0.098。界面の位置は off = 0.001・0.01（面の上は off = 0 にあたるが、この模型では
           行 j0 が空になるので、0.001 で代える）。

見込み（実行の前に固定）
  (R1) 粘度比 1：c_1(N = 64) ÷ c_1(N = 32) は 0.35〜0.65（h に比例）。密度比 100・300・1000、off 2 通りの全て。
  (R2) 粘度比 55：c_1 は、同じ N・密度比・off の粘度比 1 の値の 3 倍以上（粘度の跳びを通じた帰還が加わる）。
  (R3) 粘度比 1 の c_1 は、時刻 t ≤ 1 のうちに最大に達し、その後は減る（c(t = 8) < c_1）：定常の基底では帰還が無い。
  (R4) 記録だけ：c_1 の値と、0.3・0.03（読みの前提にあたる線）との大小。**模型の c_1 が、N = 32 で 0.03 以上、N = 64 で 0.03 未満なら、
       (H1) は、本番の INVALID の並びと合う。そうでなければ、(H1) だけでは説明できない**（雑音の水準 n0 の N への依存など、別の原因）。
  限界：基底をステップの中で凍結した線形の模型（後退 Euler の 1 段。S1 ではない）。値は、試作の値と一致するとは限らない。向きと、N への依存を見る。

実行：python design/checks/319_v2_seed_response.py        （numpy。数分）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("lc", pathlib.Path(__file__).with_name("319_v2_linear_coupled.py"))
LC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LC)
_base = LC.base_and_ops


def response(n, ratio, mu, off, m=8, dtn=0.098, t_end=8.0):
    k = 2.0 * np.pi * m
    b0 = _base(n, k, off, ratio, mu)
    h, rho, mun, j0 = b0["h"], b0["rho"], b0["mun"], b0["j0"]
    A = np.zeros((n, n))
    for j in range(n):
        lo = mun[j] / h**2 * (2.0 if j == 0 else 1.0)
        hi = mun[j + 1] / h**2 * (2.0 if j == n - 1 else 1.0)
        A[j, j] = lo + hi
        if j > 0:
            A[j, j - 1] = -lo
        if j < n - 1:
            A[j, j + 1] = -hi
    dt = dtn / n
    steps = int(np.ceil(t_end / dt))
    Binv = np.linalg.inv(np.diag(rho) / dt + A)
    U = np.zeros(n)
    x = np.zeros(1 + n + (n - 1), complex)
    x[0] = 1.0
    cs, ts = [], []
    cur = {}
    LC.base_and_ops = lambda *a, **kw: dict(b0, **cur)
    try:
        for s in range(steps):
            U1 = Binv @ (rho * U / dt + 1.0)
            cur = {"U": U1, "F": (U1[j0] - U[j0]) / dt * rho[j0]}
            LC.base_and_ops = lambda *a, **kw: dict(b0, **cur)
            x = LC.step_matrix(n, m, dtn, off=off, ratio=ratio, mu=mu, alpha=1.0, base_flow=True) @ x
            U = U1
            cs.append(float(np.abs(x[1:]).max()))
            ts.append((s + 1) * dt)
    finally:
        LC.base_and_ops = _base
    cs, ts = np.array(cs), np.array(ts)
    first = ts <= 1.0 + 1e-12
    return cs[first].max(), float(ts[first][cs[first].argmax()]), cs[-1], float(abs(x[0]))


if __name__ == "__main__":
    print("体積率の種（モード 8、振幅 1）に対する応答 c = max(|δu|, |δv|)。c_1 = t ≤ 1 の最大（その時刻）、c(8)、|δf(8)|")
    out = {}
    for visc in (1.0, 55.0):
        for ratio in (100.0, 300.0, 1000.0):
            for off in (0.001, 0.01):
                for n in (32, 64):
                    c1, t1, c8, f8 = response(n, ratio, (1.0, 1.0 / visc), off)
                    out[(visc, ratio, off, n)] = c1
                    print("   粘度比 %-3g 密度比 %-5g off %-6g N = %-3d c_1 = %.3e（t = %.3f） c(8) = %.3e  |δf(8)| = %.4f"
                          % (visc, ratio, off, n, c1, t1, c8, f8), flush=True)
                print("      c_1(64)/c_1(32) = %.3f" % (out[(visc, ratio, off, 64)] / out[(visc, ratio, off, 32)]), flush=True)
    print("(R2) 粘度比 55 ÷ 粘度比 1 の c_1：" + "  ".join("%.1f" % (out[(55.0, r, o, n)] / out[(1.0, r, o, n)]) for r in (100.0, 300.0, 1000.0) for o in (0.001, 0.01) for n in (32, 64)))
    print("ok")
