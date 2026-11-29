"""監修：design/240 の 2.2 節「要求 3・4 を両立するのは、段の問題を連成して解く場合だけ」の反例の確認。

g_x を、持ち越さず、反復もせず、ステップの初めの状態 u^n だけから作る（圧力の Poisson 方程式の形。射影 1 回の追加）：
    g_x = -(I - P)(V u^n + a)
定常では g_x = g が厳密に成り立ち（要求 3）、持ち越した量に依らない（要求 4）。分割は各段 1 回の通過。
  S1/pp  : S1 の各段を、この g_x の 1 回の通過に置き換える
  S1/pp2 : 同じ g_x から 2 回の通過
同じ模型・同じ表（design/checks/240_stage_stokes.py）で、次数・硬い極限・定常・履歴を測る。
usage: OMP_NUM_THREADS=1 python -u audit/d240/one_pass.py   （表の乱数の種を変える：SEED=2 など）
"""
import importlib.util
import os

import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "..", "design", "checks", "240_stage_stokes.py")
_s = importlib.util.spec_from_file_location("v240", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

_orig = m.make_step


def make_step(M, vscale, name, k=None):
    if name not in ("pp",):
        return _orig(M, vscale, name, k)
    S = m.Stage(M, vscale)
    B = lambda c, q: np.einsum("ijk,j,k->i", M["T"], c, q)
    F, I, P = M["F"], S.I, S.P

    def step(u, t, dt, g):
        fh = F(t + 0.5 * dt)
        gx = -(I - P) @ (S.V @ u + B(u, u) + fh)
        U, _ = S.split(u + 0.5 * dt * (B(u, u) + fh), 0.5 * dt, gx, k)
        a = B(U, U) + fh
        gx = -(I - P) @ (S.V @ u + a)
        U1, g1 = S.split(u + m.GAM * dt * a, m.GAM * dt, gx, k)
        k1 = (U1 - u) / (m.GAM * dt)
        U2, g2 = S.split(u + (1.0 - m.GAM) * dt * k1 + m.GAM * dt * a, m.GAM * dt, gx, k)
        return U2, g2

    return step


m.make_step = make_step
m.SCHEMES = (("c", "c", None), ("S1", "S1", None), ("S1/pp", "pp", 1), ("S1/pp2", "pp", 2))
# steady_table: "pp" does not carry g (the generic branch with a carried g also works, g is ignored)
if __name__ == "__main__":
    seed = int(os.environ.get("SEED", "0"))
    if seed:
        base = m.v214.model
        rng_seed = seed

        def model(*a, **kw):
            orig_rng = np.random.default_rng
            np.random.default_rng = lambda s=None: orig_rng(None if s is None else s + 1000 * rng_seed)
            try:
                return base(*a, **kw)
            finally:
                np.random.default_rng = orig_rng

        m.v214.model = model
    np.set_printoptions(linewidth=200)
    for f in (m.order_table, m.stiff_table, m.steady_table, m.steady_linear_table, m.history_table):
        try:
            f()
        except Exception as exc:  # noqa: BLE001
            print("   (%s failed: %r)" % (f.__name__, exc))
