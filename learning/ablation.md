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

### WikiCS [run]

Tuned values: τ = 0.11, ε = 0.43. Reference at 40%: tuned standard GCN 75.5. Test accuracy (%), mean over 5 seeds (std 0.2–0.6).

| τ | VAE σ² = 0.5 | VAE σ² = 0.002 | $N_{\text{eff}}/\deg$ (0.5 / 0.002) |
|---|---|---|---|
| 0.01 | 83.0 | 83.0 | 0.15 / 0.14 |
| 0.03 | 83.9 | 83.5 | 0.31 / 0.24 |
| 0.1 | **84.2** | **84.3** | 0.73 / 0.55 |
| 0.3 | 83.7 | 84.1 | 0.95 / 0.88 |
| 1 | 83.5 | 83.6 | 0.99 / 0.99 |
| 3 | 83.3 | 83.4 | 1.00 / 1.00 |
| 10 | 83.5 | 83.5 | 1.00 / 1.00 |

| ε | VAE σ² = 0.5 | VAE σ² = 0.002 | $N_{\text{eff}}/\deg$ (0.5 / 0.002) |
|---|---|---|---|
| 0 | 84.1 | 84.2 | 0.53 / 0.33 |
| 0.1 | 84.3 | 84.2 | 0.57 / 0.38 |
| 0.25 | 84.1 | 84.1 | 0.65 / 0.46 |
| 0.5 | 84.0 | 84.4 | 0.80 / 0.64 |
| 0.75 | 83.8 | 83.9 | 0.94 / 0.87 |
| 0.9 | 83.7 | 83.6 | 0.99 / 0.97 |
| 1 (uniform) | 83.3 | 83.5 | 1.00 / 1.00 |

### PubMed [run]

Tuned values: τ = 0.077, ε = 0.89. Reference at 40%: tuned standard GCN 84.0. Std 0.1–0.4.

| τ | VAE σ² = 0.5 | VAE σ² = 0.002 | $N_{\text{eff}}/\deg$ (0.5 / 0.002) |
|---|---|---|---|
| 0.01 | 89.1 | 89.1 | 0.95 / 0.96 |
| 0.03 | 89.1 | 89.1 | 0.97 / 0.97 |
| 0.1 | 89.2 | 89.2 | 0.99 / 0.99 |
| 0.3–10 | 89.1 | 89.0–89.1 | 1.00 / 1.00 |

| ε | VAE σ² = 0.5 | VAE σ² = 0.002 | $N_{\text{eff}}/\deg$ (0.5 / 0.002) |
|---|---|---|---|
| 0 | 89.2 | 88.3 | 0.62 / 0.47 |
| 0.1 | 89.1 | 88.1 | 0.66 / 0.52 |
| 0.25 | 89.3 | 88.4 | 0.73 / 0.59 |
| 0.5 | 89.2 | 88.6 | 0.85 / 0.75 |
| 0.75 | 89.3 | 89.0 | 0.95 / 0.92 |
| 0.9 | 89.2 | 89.0 | 0.99 / 0.98 |
| 1 (uniform) | 89.2 | 89.2 | 1.00 / 1.00 |

(With ε fixed at the tuned 0.89, the τ sweep barely moves the weights; the ε sweep at τ = 0.077 does.)

**Observations** (not conclusions):
- **WikiCS:** VAE weighting with ε ≤ 0.5 and τ ≈ 0.1 is 0.7–0.9 pp above ε = 1, matching the tuned comparison. Very small τ (weights concentrated on very few neighbors) costs about 1 pp.
- **PubMed:** τ has no visible effect. With the σ² = 0.002 VAE, low ε makes the weights non-uniform and costs about 1 pp; with σ² = 0.5 nothing changes.
- **All three:** the gap between the tuned standard GCN and *every* setting of our layer (WikiCS ≈ 8 pp, PubMed ≈ 5 pp, Cora ≈ 0) is much larger than any τ / ε effect.

**Figure:** `presentation/figures/ablation_tau_eps.pdf` (rows τ / ε, one column per dataset, tuned standard GCN dashed, tuned value dotted), on the slide "Ablation Results: Accuracy vs τ and ε at 40% Injection".

## Where the advantage comes from (2026-12-09)

Luis asked where the advantage comes from, for the VAE and for the VGAE. Claude split it using the ablation; the reading is ours.

**Two parts at 40% injection, everything tuned:**

| | Cora | WikiCS | PubMed |
|---|---|---|---|
| **1. Layer:** uniform control (ε = 1) − tuned standard GCN | ≈ 0 (83.5 vs 83.4) | +7.7 (83.3 vs 75.5) | +5.2 (89.2 vs 84.0) |
| **2. VAE weighting:** best ε < 1 − ε = 1, same layer | ≈ 0 | +0.7 to +0.9 | ≈ 0 (σ² = 0.002, low ε: ≈ −1) |

(The uniform control here is the hyperopt run's ε = 1 model, which reuses the weighted model's tuned training settings.)

- **Part 1 (the layer) is almost all of it**, and it survives tuning the standard GCN on WikiCS and PubMed, but not on Cora at 40%.
  - *Hypothesis (not tested):* in a standard GCN a node's own features are one term in the normalized sum, weighted about $1/(\deg+1)$, so injected edges dilute them. Our layer gives the node's own state a separate transform $W_{\text{self}}h_v$. WikiCS has the highest degree (≈ 52 at 40%) and the largest layer gap.
  - *Test:* the layer ablation: the same weights in `GCNConv` (`edge_weight`), and our layer without $W_{\text{self}}$. Ours to write.
- **Part 2 (VAE weighting) adds a little, only on WikiCS**, the one dataset where the embedding separates edges (AUC 0.78–0.87), the weights become non-uniform ($N_{\text{eff}}/\deg$ 0.55–0.73 at the best τ) and injected edges get less than their share (36–42% vs 51%). Forcing sharper weights where separation is weak hurts.

### The real gap, and why it grows with injection (2026-12-09)

Luis asked what the real gap is and why 100% injection gives a bigger advantage. The real gap is **uniform control − standard GCN**: both tuned on their own, no edge scores. From the clean comparison (slide 12h, the standard GCN row with its sign flipped):

| Uniform − standard (pp) | Cora | WikiCS | PubMed | arxiv |
|---|---|---|---|---|
| 40% injection | +1.5 | +7.3 | +4.8 | +1.7 |
| 100% injection | +3.7 | +12.0 | +6.8 | +5.5 |

The VAE adds at most +1.3 on top of this (and is negative on Cora). So the gap is the layer, and it grows with injection on every dataset.

**Why it grows** (hypothesis, not tested; the two points below are explained in the next section):
1. **Self-feature dilution.** Toy node with 4 real neighbors: in a standard GCN its own share is $1/(\deg+1) = 1/5 = 20\%$ when clean, $1/9 \approx 11\%$ at 100% injection (deg 8). Our layer keeps $W_{\text{self}}h_v$ separate, so the node's own share is not diluted. More injection means more dilution, so the gap widens.
2. **Random neighbors average out** toward the global mean, a near-constant vector for every node, so they shift all nodes alike instead of pulling toward one wrong class.

**Slide 12b link:** our sentence there ("an inserted edge changes the weights of the other neighbors") is close to point 1, but what differs between the two models is what happens to the node's *own* features. Rewording is ours.

### How does the layer handle fake edges at 100%? (2026-12-09)

Luis asked how the layer finds the fake edges at 100% injection. **It doesn't.** The uniform control (ε = 1) weights every neighbor equally, real or fake, and is as robust as the VAE-weighted version (untuned, 100%: about +3.8 / +17.7 / +9.5 pp over standard GCN on Cora / WikiCS / PubMed for both). The robustness comes from how the layer aggregates, not from detecting fake edges.

**Why it might cope without finding them** (Claude's explanation, a hypothesis, not tested):

1. **Random neighbors average out to almost the same vector for every node.** With a fraction $q$ of $v$'s neighbors injected,
   $$\text{neighbor mean}(v) \approx (1-q)\,m_{\text{real}}(v) + q\,m_{\text{fake}}(v).$$
   The fake neighbors are random nodes from random classes, so $m_{\text{fake}}(v)$ is close to the global feature mean, nearly the same for every node, and closer the more fake neighbors there are. So the fakes mostly add a near-constant shift plus noise, not a pull toward one wrong class. The class signal survives in $m_{\text{real}}(v)$, scaled by $(1-q)$; $W_{\text{nbr}}$ can rescale it. (Correction: an earlier version said "the bias can absorb the shift", but `WeightedGCNLayer` has no bias. The shift is roughly the same vector added to every node, so it does not favor any class.)
2. **Own features have their own path.** $W_{\text{self}}h_v + W_{\text{nbr}}\cdot\text{(neighbor mean)}$ never mixes $v$'s own features with its neighbors'. In a standard GCN, $v$'s own features are one term weighted about $1/(\deg+1)$; at 100% degrees roughly double, halving that share, and with symmetric normalization a fake neighbor counts as much as a real one.

**Fit with the data:** the tuned gap is largest on WikiCS (+7.7 pp at 40%, highest degree), then PubMed (+5.2), and ≈ 0 on Cora. Consistent with the explanation, not proof of it.

**What the weighting adds:** on WikiCS fake edges get 36–42% of the weight while making up 51% of neighbors (+0.7 to +0.9 pp). On Cora and PubMed the weights stay ≈ uniform, so they don't find fake edges at all.

**Checks that would separate the two mechanisms** (ours to design and write):
- our layer **without** $W_{\text{self}}$: if robustness drops, the self path matters;
- the same uniform weights in a standard `GCNConv`: if still robust, the normalized mean is doing the work;
- cheap measurement: distance of $m_{\text{fake}}(v)$ from the global mean as the number of fake neighbors grows (tests point 1 directly).

**VGAE (no results yet):** it would use the same layer, so it inherits part 1; its own contribution can only show up in part 2 (VGAE-weighted − uniform). Possible sources:
1. Structure in the scores: on WikiCS, Adamic–Adar alone reaches per-node AUC 0.91.
2. Features + structure together, which could help on Cora and PubMed, where features separate better (0.82, 0.89).
3. A risk: the GCN encoder already passes messages over injected edges and the decoder learns to score every observed edge high, so in-sample scores can look good without being reliable.

The VGAE harness (`scripts/run_vgae_diagnostics.py`) measures per-node AUC, $N_{\text{eff}}/\deg$ and injected weight vs share; the clean comparison then shows whether that turns into accuracy over the uniform control.

## Decisions

- ⏳ How to read the ablation on the slide (ours).
- ⏳ Whether to repeat it with the code after `1a586b1` (degree-weighted ε-term), where ε = 1 is no longer uniform.
