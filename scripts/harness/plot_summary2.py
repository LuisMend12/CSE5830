import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
a = pd.read_csv("results/server_2026-12-07/summary.csv"); b = pd.read_csv("results/server_2026-12-07_eps1/summary.csv")
da = pd.read_csv("results/server_2026-12-07/degradation_summary.csv"); db = pd.read_csv("results/server_2026-12-07_eps1/degradation_summary.csv")
series = [("Standard GCN", a, da, "Standard GCN", "#7a7a7a", "o"),
          ("Same layer, ε = 1 (uniform, control)", b, db, "Weighted GCN", "#C75B12", "s"),
          ("Same layer, ε = 0.1 (VAE-weighted)", a, da, "Weighted GCN", "#007E87", "o")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for label, s, d, m, c, mk in series:
    x = s[s.model == m]; y = d[d.model == m]
    axes[0].errorbar(x.edge_rate*100, x["mean"]*100, yerr=x["std"]*100, marker=mk, ms=4, capsize=3, color=c, label=label)
    axes[1].errorbar(y.edge_rate*100, y["mean"]*100, yerr=y["std"]*100, marker=mk, ms=4, capsize=3, color=c, label=label)
axes[0].set(xlabel="Injected edges (% of original)", ylabel="Test accuracy (%)", title="Test accuracy (mean ± std, 5 seeds)")
axes[1].set(xlabel="Injected edges (% of original)", ylabel="Drop vs clean (pp)", title="Accuracy drop relative to 0%")
for ax in axes: ax.grid(alpha=.3)
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("presentation/figures/accuracy_vs_rate.pdf"); fig.savefig("presentation/figures/accuracy_vs_rate.png", dpi=110)
