# Experiment harness

Scripts that produced the numbers and figures in the slides and report. They are
**harness only**: they call the project's own models, VAE training, edge injection,
split and training loop, and do not change any model.

## Code version

All reported results used the model code **before commit 1a586b1** (frozen VAE mean
$\mu$, RBF score, uniform $\epsilon$-term $\epsilon/|\mathcal{N}(v)|$). Current `main`
samples $z$ and uses a degree-weighted $\epsilon$-term, so it gives different numbers.
To reproduce, run the harness against the older code, for example:

```bash
git worktree add ../cse5830-reported eae844f      # last commit before 1a586b1
cp -r scripts/harness ../cse5830-reported/scripts/
cd ../cse5830-reported
```

## How to run

Run from the repository root with the root on the import path (the scripts import
`models`, `utils` and each other):

```bash
PYTHONPATH=.:scripts/harness python scripts/harness/<script>.py <args>
```

Environment: `environment.yml` (PyTorch, PyTorch Geometric, scikit-learn, scipy,
hyperopt; `ogb` for ogbn-arxiv). We ran on a GPU server; set `MPLBACKEND=Agg` for plots.
Outputs are written to the current directory (`results_*` folders and CSVs; `results/`
is gitignored).

## Scripts

| Script | What it does | Slides / report |
|---|---|---|
| `run_multi.py <Dataset> [epsilon]` | First run: `main.py` settings on Cora, WikiCS, PubMed (5 seeds, 0–100%); `epsilon=1` gives the uniform control | Results slides 11–12c |
| `plot_summary2.py` | Cora accuracy vs injection rate, standard / control / VAE-weighted (reads `results/server_2026-12-07` and `results/server_2026-12-07_eps1`) | `accuracy_vs_rate.pdf` |
| `plot_multi.py <results_root> <out>` | Same, all three datasets | `accuracy_by_dataset.pdf` |
| `cmp_eps.py <run_dir> <eps1_dir>` | Paired difference, VAE-weighted minus control, by seed | Slide 12c |
| `hpo.py <Dataset> [trials]` | hyperopt TPE tuning (validation accuracy, 40% injection, seed 1) and evaluation | Slides 12d–12e |
| `diag_separation.py <Dataset> [seeds]` | Per-node and global ROC-AUC of edge scores, real vs injected (raw $x$ / $\mu$, RBF / cosine, $\beta$) | Slide 13c, report Table AUC |
| `diag_structural.py <Dataset>` | Same for common neighbors, Jaccard, Adamic–Adar, preferential attachment | Slide 13e |
| `sweep_var.py <Dataset>` | VAE decoder variance $\sigma_x^2$ sweep, GCN advantage over the control | Slide 13d |
| `baselines.py <Dataset> [trials]` | Clean comparison: every model tuned on its own on selection seed 101, evaluated on seeds 1–5 × 7 rates (incl. ogbn-arxiv) | Slides 12f–12h, report Fig./Table |
| `arxiv_data.py` | ogbn-arxiv loader (official split) and sparse edge injection (same distribution as `utils.inject_edges`) | used by `baselines.py` |
| `diag_neff.py <Dataset> [seeds]` | Effective neighbors $N_{\text{eff}}/\deg$ and weight on injected edges vs their share | Slide 13e2 |
| `ablation.py <Dataset>` | $\tau$ and $\epsilon$ sweeps at 40% injection, seeds 1–5 (needs `results_hpo_<D>/best_params.json` from `hpo.py`) | Slide 14b |
| `fig_clean.py <src> <out>` | Clean-comparison figure | `clean_comparison.pdf` |
| `fig_neff.py <src> <out>` | Effective-neighbors figure | `neff_weights.pdf` |
| `fig_ablation.py <ablation_dir> <hpo_dir> <out_stem>` | Ablation figure | `ablation_tau_eps.pdf` |

The VGAE diagnostics are in `scripts/run_vgae_diagnostics.py` (they use the current
`models/vgae.py`).
