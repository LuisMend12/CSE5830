# Analysis So Far (2026-12-09)

A summary of where the project stands, written when Luis asked to analyze what we have. Items are labeled as **observed** (measured), **hypothesis** (not yet tested), or **decision** (ours). Everything was measured with the code before commit `1a586b1` ($\mu$, RBF, uniform ε part). Details and raw numbers are in the linked notes.

---

## 1. The current approach

1. **VAE on features**: an MLP (1433 → 256 → 64) trained with MSE + KL, β = 1, for 200 full-batch steps on training nodes. We freeze it and keep the mean $\mu$.
2. **Edge score**: $s(v,u) = \exp(-\lVert\mu_v - \mu_u\rVert^2 / 2\sigma^2)$, with σ = mean edge distance.
3. **Weights**: $p(u \mid v) = (1-\epsilon)\,\text{softmax}(s/\tau) + \epsilon/\lvert N(v)\rvert$.
4. **Layer**: $W_{self} h_v + W_{nbr} \sum_u p(u \mid v)\, h_u$. This is a weighted **mean**, unlike `GCNConv`'s degree normalization.

## 2. What the evidence says

| Question | Observed | Strength | Source |
|---|---|---|---|
| Does our model beat the standard GCN under injection? | Yes. At 100% injection: WikiCS +17.7, PubMed +9.5, Cora +3.8 pp | Strong | [control-analysis.md](control-analysis.md) |
| …but is that gain from the VAE? | Mostly not. The ε = 1 control (no VAE) gets nearly the same gain on all 3 datasets, untuned | Strong | [control-analysis.md](control-analysis.md) |
| Does the VAE weighting add anything over its control? | Untuned: within noise. Tuned: WikiCS +0.7 to +1.0 pp at ≥ 40% injection (5/5 seeds); Cora mixed; PubMed ≈ 0 | Moderate (caveats; clean comparison running) | [project-overview.md](project-overview.md), [clean-comparison.md](clean-comparison.md) |
| Do the weights rank real edges above fake ones? | Weakly. Per-node AUC 0.59 / 0.78 / 0.66 (Cora / WikiCS / PubMed). At τ = 0.5 the weights are nearly uniform | Strong | [separation-experiments.md](separation-experiments.md) |
| Is the VAE learning? | Barely. Reconstruction is worse than predicting the average, with 0 active units, and the loss is still falling at epoch 200 | Strong (consistent with collapse + undertraining, not proof of collapse) | [vae-explained.md](vae-explained.md) |
| Can simple signals do better? | Yes. Raw-feature cosine 0.82 / 0.89 / 0.89; Adamic–Adar 0.71 / **0.91** / 0.57 | Strong | [vgae.md](vgae.md) |
| Does a better VAE help? | On WikiCS, a smaller σ_x² makes the VAE learn (AUC 0.87) and adds +0.1 to +0.15 pp. Cora barely improves; PubMed stays collapsed | Weak to moderate | [vae-optimization.md](vae-optimization.md) |

## 3. How the pieces connect (hypothesis)

The evidence suggests a chain of bottlenecks:

```
VAE barely learns ──► μ separates fake edges weakly ──► weights stay near uniform ──► gain ≈ uniform control
 (likelihood, steps,      (AUC 0.59–0.78 vs            (τ = 0.5: injected edges
  KL pressure)              0.82–0.91 for simple         get only 4–10% less)
                            baselines)
```

- **Pattern:** the VAE weighting helps only where its edge score separates well. WikiCS has the best separation (0.78–0.87) and the only consistent gain. Cora and PubMed separate worse (≤ 0.72) and show no gain. With three datasets, this is a hypothesis.
- **Second hypothesis:** the large gain over the standard GCN comes from the **layer** (mean aggregation + separate self-weight), not from the weighting. Which part of the layer is responsible hasn't been tested.

## 4. Ways to improve, ordered by how well the evidence supports them

**A. Make the VAE actually learn.** This is best supported and cheapest.
- More gradient steps (mini-batches or more epochs), stopping on held-out reconstruction.
- A likelihood that fits each dataset: Bernoulli for Cora; rescale or standardize PubMed (its total variance of 0.15 is why reconstruction barely counts).
- KL annealing or free bits.
- *Evidence:* when the WikiCS VAE learned, its AUC went 0.75 → 0.87, near the raw-feature bar of 0.89.
- *Target:* reconstruction below the average baseline first, then per-node AUC near 0.82 / 0.89 / 0.89.
- See [vae-optimization.md](vae-optimization.md).

**B. Sharper weights.**
- Tuning picked τ = 0.08–0.36, well below 0.5, and the selectivity table shows that a smaller τ makes the weights more selective.
- τ only helps once the ranking is good, so do A first.
- Consider cosine on $\mu$ instead of RBF: it was the most stable score across β.

**C. Graph structure (VGAE; Luis's chosen direction).**
- On WikiCS, structure (0.91) beats every other score. On Cora and PubMed, structure alone is weak (0.71 and 0.57).
- So a VGAE that uses **features + structure** has the best chance on all three datasets.
- The main design risk is training on the noisy graph. Suggested start: cross-fitting + encoder protection, then the noise-aware posterior.
- See [vgae.md](vgae.md).

**D. Score with the probabilistic model itself.** Use the VAE/VGAE decoder likelihood, or a posterior over "this edge is real", as the edge weight instead of a distance. This is the most PGM-style option, but it needs A or C working first.

**E. Rigor, which decides what we can claim.**
- **Clean comparison (running):** separate selection and evaluation seeds, a control tuned on its own, and the Adamic–Adar and raw-feature baselines **in the GCN**.
- **Control after `1a586b1`:** uniform, or Laurin's degree-based weights?
- **Layer hypothesis:** compare `GCNConv` with learned edge weights against our layer. That is the symmetric-layer idea ([symmetric-vae-layer.md](symmetric-vae-layer.md)), currently on hold.

## 5. What the running comparison will tell us

1. Whether the VAE still beats a **properly tuned** control.
2. Whether the better WikiCS VAE helps once τ is retuned.
3. Whether the VAE beats **Adamic–Adar and raw-feature cosine in the GCN**. If the simple baselines win, the VAE or VGAE first has to earn its place on separation.

## 6. Decisions

- ⏳ What to fix first: the VAE (A), or go straight to the VGAE (C)?
- ⏳ Framing for the report. For example, "VAE weighting helps where it separates" (a conditional positive) vs. "most of the gain comes from the layer" (a controlled finding). The clean comparison will inform this.
- ⏳ Which control to use going forward, after `1a586b1`.
- ⏳ Where is the bottleneck: the VAE's training, the edge score, or the weighting?
