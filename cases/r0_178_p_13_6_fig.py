"""#178 design/178 13.6: the envelopes m_k of the fixed physical place (offset 0.0137) at N = 32 (note 138), 64, 128.

    python -m cases.r0_178_p_13_6_fig     # docs/figures/r0_178_p_13_6.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    base = [r for r in json.load(open(os.path.join("docs", "figures", "r0_178_p.json")))
            if r["form"] in ("P0", "P2") and r.get("eps") == 1e-12 and r.get("kind_p") == "R" and r.get("n") == 32
            and abs(r["d_cells"] - 0.44) < 1e-9 and r["t_end"] == 20 and r.get("dt_scale", 1) == 1]
    new = json.load(open(os.path.join("docs", "figures", "r0_178_p_13_6.json")))
    colors = {32: "#2a6fdb", 64: "#e07b00", 128: "#1a9e5c"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, form in zip(axes, ("P0", "P2")):
        for r in sorted(base + new, key=lambda r: r["n"]):
            if r["form"] != form:
                continue
            k = list(range(1, len(r["envelope"]) + 1))
            ax.semilogy(k, r["envelope"], "-o", ms=3, lw=2, color=colors[r["n"]],
                        label="N = %d (%.2f cells), sigma %.2f" % (r["n"], r["offset"] * r["n"], r["sigma"]))
        ax.set_title("%s: offset 0.0137 (a length)" % form)
        ax.set_xlabel("k (interval (k-1, k] of t)")
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("m_k = max |u| over the interval")
    fig.tight_layout()
    fig.savefig(os.path.join("docs", "figures", "r0_178_p_13_6.png"), dpi=150)


if __name__ == "__main__":
    main()
