import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Args: results root (folder holding server_* runs), output path without extension
root, out = sys.argv[1], sys.argv[2]
MAIN = {d: f"{root}/server_2026-12-07_multi/results_{d}/summary.csv" for d in ["Cora", "WikiCS", "PubMed"]}
CTRL = {"Cora": f"{root}/server_2026-12-07_eps1/summary.csv",
        "WikiCS": f"{root}/server_2026-12-07_multi_eps1/results_WikiCS_eps1/summary.csv",
        "PubMed": f"{root}/server_2026-12-07_multi_eps1/results_PubMed_eps1/summary.csv"}
# (label, source, model column, color, marker)
SERIES = [("Standard GCN", MAIN, "Standard GCN", "#7a7a7a", "o"),
          ("Same layer, ε = 1 (uniform, control)", CTRL, "Weighted GCN", "#C75B12", "s"),
          ("Same layer, ε = 0.1 (VAE-weighted)", MAIN, "Weighted GCN", "#007E87", "o")]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, d in zip(axes, MAIN):
    for label, src, model, color, marker in SERIES:
        s = pd.read_csv(src[d])
        x = s[s.model == model]
        ax.errorbar(x.edge_rate * 100, x["mean"] * 100, yerr=x["std"] * 100,
                    marker=marker, ms=4, capsize=3, color=color, label=label)
    ax.set(title=d, xlabel="Injected edges (% of original)")
    ax.grid(alpha=.3)
axes[0].set_ylabel("Test accuracy (%)")
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png", dpi=110)
