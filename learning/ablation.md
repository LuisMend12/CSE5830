# Ablation: τ and ε (2026-12-09)

Luis asked to run the τ and ε ablation for the slide "Ablations: τ and ε". This note records the setup and the results as they come in. Reading them is ours to do. Symbols are in [notation.md](notation.md).

## What the two knobs do

$$p(u\mid v) = (1-\epsilon)\,\operatorname{softmax}_{u}\big(s(v,u)/\tau\big) + \epsilon\cdot\tfrac{1}{|\mathcal N(v)|}$$

- **τ (temperature):** small τ sharpens the softmax toward the most similar neighbors; large τ flattens it toward uniform.
- **ε (mixing):** ε = 0 is purely the VAE-based softmax; ε = 1 is the uniform control.
- How far the weights actually move from uniform is measured by $N_{\text{eff}}/\deg$ (see [analysis-so-far.md](analysis-so-far.md) §6): 1 = uniform.

## Setup [run]

- Code before `1a586b1` (μ, RBF, uniform ε-term), on nitro. Script: `ablation.py` (harness only, it calls the project's own `train_vae`, `inject_edges`, `calculate_neighbor_weights` and training).
- **Fixed injection rate 40%**, seeds 1–5, same split as before (60/20/20).
- **Training settings** (lr, weight decay, dropout, hidden size) fixed at the hyperopt-tuned weighted settings from 2026-12-08.
- **τ sweep:** 0.01, 0.03, 0.1, 0.3, 1, 3, 10, with ε at its tuned value.
- **ε sweep:** 0, 0.1, 0.25, 0.5, 0.75, 0.9, 1, with τ at its tuned value. ε = 1 is the uniform control.
- **Two VAEs:** σ_x² = 0.5 (β = 1, the reported one) and σ_x² = 0.002 (β = 0.004, the better WikiCS VAE from the variance sweep).
- Recorded: test and validation accuracy, and $N_{\text{eff}}/\deg$ of the weights.
- **Caveat:** seed 1 at 40% was the hyperopt tuning graph, so the tuned point has a slight advantage on seed 1.
- Not run on ogbn-arxiv (no tuned settings for it yet).

## Results

### Cora [run]

Tuned values: τ = 0.36, ε = 0.31. Test accuracy (%), mean ± std over 5 seeds. Reference at 40%: tuned standard GCN 83.4.

**τ sweep** (ε = 0.31):

| τ | VAE σ² = 0.5 | VAE σ² = 0.002 | $N_{\text{eff}}/\deg$ (σ² = 0.5 / 0.002) |
|---|---|---|---|
| 0.01 | 78.6 ± 1.5 | 78.9 ± 2.2 | 0.44 / 0.42 |
| 0.03 | 80.3 ± 1.0 | 80.3 ± 0.8 | 0.56 / 0.49 |
| 0.1 | 83.2 ± 1.3 | 81.6 ± 0.9 | 0.80 / 0.68 |
| 0.3 | 84.5 ± 0.8 | 83.7 ± 0.7 | 0.95 / 0.89 |
| 1 | 83.1 ± 1.2 | 83.5 ± 1.1 | 0.99 / 0.98 |
| 3 | 83.6 ± 1.5 | 83.5 ± 0.6 | 1.00 / 1.00 |
| 10 | 83.5 ± 1.6 | 83.7 ± 1.4 | 1.00 / 1.00 |

**ε sweep** (τ = 0.36):

| ε | VAE σ² = 0.5 | VAE σ² = 0.002 | $N_{\text{eff}}/\deg$ (σ² = 0.5 / 0.002) |
|---|---|---|---|
| 0 | 83.5 ± 0.4 | 83.8 ± 1.1 | 0.93 / 0.84 |
| 0.1 | 83.7 ± 0.7 | 83.9 ± 1.0 | 0.94 / 0.86 |
| 0.25 | 83.8 ± 0.9 | 83.7 ± 0.8 | 0.96 / 0.90 |
| 0.5 | 83.4 ± 1.5 | 83.8 ± 1.2 | 0.98 / 0.95 |
| 0.75 | 83.5 ± 1.2 | 83.7 ± 0.7 | 0.99 / 0.99 |
| 0.9 | 83.3 ± 1.1 | 83.6 ± 1.2 | 1.00 / 1.00 |
| 1 (uniform) | 83.5 ± 1.6 | 83.5 ± 1.6 | 1.00 / 1.00 |

**Observations** (not conclusions):
- Small τ lowers accuracy: at τ = 0.01–0.03 the weights are concentrated ($N_{\text{eff}}/\deg$ 0.42–0.56) and accuracy drops by about 3–5 pp.
- The best τ (≈ 0.3) is where the weights are still close to uniform (0.95).
- Across ε, all values are within about 0.5 pp, inside the seed spread (about ±1 pp).
- The sharper σ² = 0.002 VAE does not help on Cora.
- ⏳ What this says about the weighting on Cora (ours).

### PubMed, WikiCS

Running on nitro. They will be added here, together with the figure (`presentation/figures/ablation_tau_eps.pdf`: rows τ / ε, one column per dataset, tuned standard GCN as a reference line).

## Decisions

- ⏳ How to read the ablation on the slide (ours).
- ⏳ Whether to repeat it with the code after `1a586b1` (degree-weighted ε-term), where ε = 1 is no longer uniform.
