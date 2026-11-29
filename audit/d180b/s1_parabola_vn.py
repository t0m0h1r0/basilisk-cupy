"""監修：design/180 の 2 本目。S1 の土台（半ステップの予測 + 中点の輸送）に面の値を Fromm / 放物線（H1）で入れた場合の、
線形（制限なし、一定の速度、分割なし）の安定限界。  python audit/d180b/s1_parabola_vn.py"""
import numpy as np

th = np.linspace(-np.pi, np.pi, 901)
sm, sp = np.exp(-1j * th), np.exp(1j * th)
face = {"Fromm": 1 + (sp - sm) / 4, "parabola H1": 1 + (sp - sm) / 4 + (sp - 2 + sm) / 12}
for name, f in face.items():
    D = -(1 - sm) * f
    for label, vec in (("1-D", (1, 0)), ("2-D diagonal", (1, 1))):
        c = 0.0
        while c < 1.5:
            cc = c + 0.005
            z = cc * vec[0] * D[:, None] + cc * vec[1] * D[None, :]
            if np.abs(1 + z * (1 + 0.5 * z)).max() > 1 + 1e-9:
                break
            c = cc
        z = 0.5 * vec[0] * D[:, None] + 0.5 * vec[1] * D[None, :]
        print("%-12s %-12s max stable Courant %.3f, |g|max at 0.5: %.6f" % (name, label, c, np.abs(1 + z * (1 + 0.5 * z)).max()))
