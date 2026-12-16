"""Figure: clean comparison, test accuracy vs injection rate (baselines_<D>_raw.csv -> clean_comparison.pdf/png)."""
import sys

import matplotlib.pyplot as plt
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
TEXT, TEXT2 = "#191919", "#666666"
MODELS = [  # (key, label, color, marker, linestyle)
    ("standard", "Standard GCN", TEXT2, "s", "--"),
    ("uniform", "Uniform (our layer, ε = 1)", "#257de0", "o", "-"),
    ("vae_s0.5", "VAE σ² = 0.5", "#f47230", "^", "-"),
    ("vae_s0.002", "VAE σ² = 0.002", "#00b894", "v", "-"),
    ("aa", "Adamic–Adar", "#f2a600", "D", "-"),
    ("cos_x", "Raw-feature cosine", "#ee7fac", "P", "-"),
]
DATASETS = ["Cora", "WikiCS", "PubMed", "ogbn-arxiv"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 4, figsize=(10.0, 2.9))
for ax, name in zip(axes, DATASETS):
    raw = pd.read_csv(f"{src}/baselines_{name}_raw.csv")
    raw["test"] *= 100
    for key, label, color, marker, ls in MODELS:
        g = raw[raw["model"] == key].groupby("edge_rate")["test"].mean()
        ax.plot(g.index * 100, g.values, color=color, linestyle=ls, linewidth=1.8 if ls == "-" else 1.2,
                marker=marker, markersize=4, label=label)
    ax.set_title(name, fontsize=9.5, color=TEXT)
    ax.set_xlabel("injected edges (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("test accuracy (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
