"""#240 V1-2b: r and q (N = 128, max) against kappa, with the class thresholds of design/240 16.4.

    python -m cases.r0t_v1_b_fig      # docs/figures/r0t_v1_b_V1-2b.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    d = json.load(open(os.path.join("docs", "figures", "r0t_v1_b_V1-2b_read.json")))
    rows = [x for x in d["rows"] if x["n"] == 128 and x["quantity"] == "max" and x["region"] == "all"]
    colors = {0.125: "#2a6fdb", 0.25: "#e07b00", 0.5: "#1a9e5c"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for t, c in colors.items():
        xs = sorted((x for x in rows if x["t"] == t), key=lambda x: x["kappa"])
        k = [x["kappa"] for x in xs]
        axes[0].semilogx(k, [x["r"] for x in xs], "-o", ms=4, lw=2, color=c, label="t = %g" % t)
        axes[1].semilogx(k, [x["q"] for x in xs], "-o", ms=4, lw=2, color=c, label="t = %g" % t)
    for y, s in ((3.3, "T2 (r >= 3.3)"), (2.5, "T1 (r <= 2.5)")):
        axes[0].axhline(y, color="#888888", lw=0.8, ls="--")
        axes[0].text(0.62, y + 0.05, s, fontsize=7, color="#555555")
    for y, s in ((1.3, "time error dominates (q <= 1.3)"), (1.8, "P (q >= 1.8)")):
        axes[1].axhline(y, color="#888888", lw=0.8, ls="--")
        axes[1].text(0.62, y + 0.05, s, fontsize=7, color="#555555")
    axes[0].set_ylabel("r = d_N(dt) / d_N(dt/2)")
    axes[1].set_ylabel("q = d_N(dt) / d_2N(dt)")
    for ax in axes:
        ax.set_xlabel("kappa (stiffness)")
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_title("V1-2b, N = 128 (max)")
    axes[1].set_title("V1-2b, q between N = 64 and 128")
    fig.tight_layout()
    fig.savefig(os.path.join("docs", "figures", "r0t_v1_b_V1-2b.png"), dpi=150)


if __name__ == "__main__":
    main()
