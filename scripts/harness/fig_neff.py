"""Figure: how far the neighbor weights are from uniform (diag_neff.csv -> neff_weights.pdf/png)."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4
TEXT, TEXT2 = "#191919", "#666666"
src, out = sys.argv[1], sys.argv[2]

df = pd.read_csv(src)
df["vae"] = df["beta"].map({1.0: "σ²=0.5", 0.004: "σ²=0.002"})
df["ratio_inj"] = df["injected_weight_mass"] / df["injected_share"]
g = df.groupby(["dataset", "vae", "setting"])[["mean_neff_over_deg", "ratio_inj"]].mean()

datasets = ["Cora", "WikiCS", "PubMed"]
combos = [("σ²=0.5", "default"), ("σ²=0.5", "tuned"), ("σ²=0.002", "default"), ("σ²=0.002", "tuned")]
labels = ["VAE σ²=0.5, τ=0.5 ε=0.1", "VAE σ²=0.5, tuned τ ε",
          "VAE σ²=0.002, τ=0.5 ε=0.1", "VAE σ²=0.002, tuned τ ε"]
panels = [("mean_neff_over_deg", "Effective neighbors / degree"),
          ("ratio_inj", "Weight on injected ÷ injected share")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1), sharey=True)
x = np.arange(len(datasets))
width = 0.19
for ax, (col, title) in zip(axes, panels):
    for i, (combo, label) in enumerate(zip(combos, labels)):
        vals = [g.loc[(d, *combo), col] for d in datasets]
        pos = x + (i - 1.5) * (width + 0.01)
        ax.bar(pos, vals, width, color=SERIES[i], label=label, linewidth=0)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(-0.5, 1.065, "uniform = 1", ha="left", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x, datasets)
    ax.set_ylim(0, 1.15)
    ax.set_title(title, fontsize=9.5, color=TEXT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("ratio (1 = uniform weights)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
