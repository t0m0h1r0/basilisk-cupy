"""監修：S1 の移流の組（予測 U^h = u + dt/2 A_c(u)、輸送は U^h の空間だけの再構成：陽的な中点則）の線形の安定限界。
定数の速度 (a, b)、周期、方向分割なし（掃過の間で面の値を更新しないので同じ）。制限なしの線形の再構成。
A_c と輸送の再構成が同じ場合と、A_c が 1 次風上の場合。usage: python audit/d240/advection_vn.py"""
import numpy as np

th = np.linspace(-np.pi, np.pi, 721)
e = np.exp(-1j * th)                                   # shift to i - 1
face = {"upwind1": np.ones_like(e),                    # face value at i+1/2 over u_i
        "fromm": 1 + 0.25 * (1 / e - e),
        "central slope (BCG-type)": 1 + 0.25 * (1 / e - e),
        "second-order upwind": 1 + 0.5 * (1 - e),
        "central": 0.5 * (1 + 1 / e)}
del face["central slope (BCG-type)"]
D = {k: -(1 - e) * v for k, v in face.items()}         # -(F_{i+1/2} - F_{i-1/2}) per unit Courant number


def stable(recon, pred, cx, cy):
    z = cx * D[recon][:, None] + cy * D[recon][None, :]
    zp = cx * D[pred][:, None] + cy * D[pred][None, :]
    g = 1 + z * (1 + 0.5 * zp)
    return np.abs(g).max() <= 1 + 1e-9


for recon in ("fromm", "second-order upwind", "central", "upwind1"):
    for pred in (recon, "upwind1"):
        for label, vec in (("1-D", (1, 0)), ("2-D diagonal", (1, 1))):
            c = 0.0
            while c < 2.0 and stable(recon, pred, (c + 0.005) * vec[0], (c + 0.005) * vec[1]):
                c += 0.005
            print("%-20s predictor %-20s %-13s max stable Courant (per direction) %.3f" % (recon, pred, label, c))
