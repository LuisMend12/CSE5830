"""Figure: tau / epsilon ablation at 40% injection (ablation_<D>.csv -> ablation_tau_eps.pdf/png).

Usage: python fig_ablation.py <ablation_dir> <hpo_dir> <out_stem>
Rows: tau sweep (eps at tuned value), eps sweep (tau at tuned value). Columns: datasets.
Lines: the two VAEs, mean test accuracy over 5 seeds with a +-1 std band.
Dashed: tuned standard GCN at 40% (hyperopt run, same seeds). Dotted: tuned value.
"""
import json
import sys

import matplotlib.pyplot as plt
import pandas as pd

SERIES = {"0.5": "#257de0", "0.002": "#f47230"}  # validated categorical slots 1-2
LABEL = {"0.5": "VAE σ²=0.5 (reported)", "0.002": "VAE σ²=0.002"}
TEXT, TEXT2 = "#191919", "#666666"
DATASETS = ["Cora", "WikiCS", "PubMed"]
abl_dir, hpo_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.6), sharey="col")
for j, name in enumerate(DATASETS):
    df = pd.read_csv(f"{abl_dir}/ablation_{name}.csv")
    df["test"] *= 100
    tuned = json.load(open(f"{hpo_dir}/results_hpo_{name}/best_params.json"))["best"]["weighted"]
    hpo = pd.read_csv(f"{hpo_dir}/results_hpo_{name}/raw_results.csv")
    std_gcn = 100 * hpo[(hpo["model"] == "Standard GCN (tuned)") & (hpo["edge_rate"] == 0.4)]["accuracy"].mean()
    for i, (sweep, col, xlabel) in enumerate((("tau", "tau", "τ (ε at tuned value)"),
                                              ("epsilon", "epsilon", "ε (τ at tuned value; ε = 1 is uniform)"))):
        ax = axes[i, j]
        for s2, color in SERIES.items():
            d = df[(df["sweep"] == sweep) & (df["vae_s2"].astype(str) == s2)]
            g = d.groupby(col)["test"].agg(["mean", "std"]).reset_index()
            ax.plot(g[col], g["mean"], color=color, linewidth=2, marker="o", markersize=4,
                    label=LABEL[s2])
            ax.fill_between(g[col], g["mean"] - g["std"], g["mean"] + g["std"], color=color,
                            alpha=0.15, linewidth=0)
        ax.axhline(std_gcn, color=TEXT2, linewidth=1, linestyle="--", label="standard GCN (tuned)")
        ax.axvline(tuned[col], color=TEXT2, linewidth=0.8, linestyle=":")
        if sweep == "tau":
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_title(name, fontsize=9.5, color=TEXT)
        if j == 0:
            ax.set_ylabel("test accuracy (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=200)
