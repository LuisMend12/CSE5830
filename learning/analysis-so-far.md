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

## 6. Effective neighbors: how far from uniform are the weights? (2026-12-09) [run]

The separation AUC says whether a score *ranks* injected edges lower. It does not say whether the weights actually move away from uniform. So we measured the weights themselves.

**Measures,** per target node $v$ with $\deg(v) \ge 2$:
- **Effective number of neighbors** $N_{\text{eff}}(v) = 1 / \sum_u p(u\mid v)^2$. It equals $\deg(v)$ when the weights are uniform. We report $N_{\text{eff}}/\deg$: 1 = uniform, smaller = more concentrated.
- **Normalized entropy** $H(v)/\log\deg(v)$, also 1 when uniform.
- **Weight on injected edges** $\sum_{u\ \text{injected}} p(u\mid v)$, compared with the injected **share** of $v$'s neighbors. Under uniform weights the two are equal.

**Setup:** code before `1a586b1` (μ, RBF, uniform ε-term), 40% injection, seeds 1–3. Two settings: the default (τ = 0.5, ε = 0.1) and the hyperopt-tuned τ/ε (Cora 0.36/0.31, WikiCS 0.11/0.43, PubMed 0.077/0.89). Script: `diag_neff.py` (measurement only; it calls the project's own `calculate_neighbor_weights`).

| Dataset | VAE | Setting | $N_{\text{eff}}/\deg$ | Norm. entropy | Weight on injected | Injected share |
|---|---|---|---|---|---|---|
| Cora | σ² = 0.5 | default / tuned | 0.97 / 0.96 | 0.99 / 0.99 | 0.31 / 0.31 | 0.32 |
| Cora | σ² = 0.002 | default / tuned | 0.91 / 0.91 | 0.96 / 0.96 | 0.30 / 0.30 | 0.32 |
| WikiCS | σ² = 0.5 | default / tuned | 0.95 / 0.76 | 0.99 / 0.96 | 0.48 / 0.42 | 0.51 |
| WikiCS | σ² = 0.002 | default / tuned | 0.89 / **0.59** | 0.98 / 0.91 | 0.43 / **0.36** | 0.51 |
| PubMed | σ² = 0.5 | default / tuned | 0.98 / 0.99 | 0.99 / 1.00 | 0.40 / 0.41 | 0.42 |
| PubMed | σ² = 0.002 | default / tuned | 0.89 / 0.98 | 0.95 / 0.99 | 0.41 / 0.42 | 0.42 |

Spread over seeds is about ±0.01. Mean degree at 40% injection: Cora 5.6, WikiCS 51.6, PubMed 6.7.

**Observations** (not conclusions):
- On **Cora and PubMed** the weights are almost uniform in every setting, and the injected edges get about the weight their share predicts. On PubMed, tuning picked ε = 0.89, which is close to the uniform control.
- **WikiCS** is the only dataset where the weights move clearly away from uniform. With the σ² = 0.002 VAE and tuned τ, injected edges get 36% of the weight while making up 51% of the neighbors. WikiCS is also the only dataset with a consistent accuracy gain over the control.
- This fits the chain in §3 (separation → weights → accuracy), but it is three datasets and does not establish it. ⏳ Our reading.

## 7. An outside plan, checked against our code (2026-12-09)

Luis brought in a written plan (feature-VAE fixes, then VGAE). Claude checked its factual claims against the code and the runs:

- **Loss scaling.** In `models/vae.py` both terms are per-node sums: reconstruction is MSE summed over features and averaged over nodes; KL is summed over the 64 latent dimensions and averaged over nodes. So the "averaged over 1,433 vs summed over 64" mismatch does not apply. The real balance knob is the implied decoder variance $\sigma_x^2 = 1/2$, which the variance sweep already tested ([vae-optimization.md](vae-optimization.md)). The VAE trains on **training-node** features only.
- **"Active units: zero"** holds at β = 1 only. After the variance sweep, Cora has 63 and WikiCS 64; PubMed stays at 0.
- **"Structural AUC 0.57" on PubMed** omits preferential attachment (0.84, with the injection caveat in [vgae.md](vgae.md)).
- **"The uniform control is exactly ε = 1"** stopped being true at `1a586b1`; the ε-term is now degree-weighted.
- **Already done from its matrix:** RBF vs cosine (separation runs) and a β sweep (variance sweep). Not done: Bernoulli likelihood on Cora, longer training with validation stopping, KL annealing. Those change the VAE, so they are ours to write.
- Its effective-neighbor diagnostic is now §6.

## 8. Candidate contributions, part by part (2026-12-09)

Luis asked what the main contribution is now. Claude laid out each part and the evidence; **which one leads the report is ours to decide** (framing is still an open decision).

| Part | What it is | Evidence so far |
|---|---|---|
| Noise model | random edges at 0–100%, uniform over non-edges; labels for analysis only | controlled, but not adversarial (PubMed pref. attachment may exploit it) |
| Feature VAE | $q(z_v\mid x_v)$, MSE + KL, frozen μ | weakest link: worse than predict-the-average at β = 1; learns on WikiCS at σ² = 0.002; PubMed collapsed |
| Edge score | RBF on μ distance | per-node AUC 0.59 / 0.78 / 0.66, below raw cosine 0.82 / 0.89 / 0.89 |
| Neighbor weighting (PGM part) | $(1-\epsilon)$ Gibbs softmax + ε uniform mixture | weights ≈ uniform on Cora/PubMed; non-uniform only on WikiCS ($N_{\text{eff}}/\deg$ 0.59); Cora ablation: sharper τ costs 3–5 pp, ε has no visible effect |
| Aggregation layer | $W_{\text{self}}h_v + W_{\text{nbr}}\sum_u p(u\mid v)h_u$ (weights sum to 1) | untuned, 100%: +3.8 / +17.7 / +9.5 pp over standard GCN, ε = 1 control ≈ same; but after tuning, Cora at 40% standard 83.4 vs uniform 83.5, so the clean comparison decides |
| Evaluation design | paired seeds, same-layer control, per-node AUC, N_eff, separate selection seed, baselines in the same layer | what turned "the VAE helps" into a precise picture |

**Strength of each possible claim:**
- The layer's normalized neighbor average is robust to random injection: strong untuned, pending the clean comparison.
- VAE weighting helps where the embedding separates: weak but consistent (WikiCS only, +0.7 to +1.0 pp, 5/5 seeds at ≥ 40%).
- Separation → non-uniform weights → accuracy: hypothesis, fits 3 datasets.
- The VAE beats simple baselines: not supported yet.

## 9. Decisions

- 🔄 What to fix first: the VAE (A), or go straight to the VGAE (C)? Luis chose to start a **standard VGAE** now (2026-12-09); see [vgae.md](vgae.md).
- ⏳ Framing for the report. For example, "VAE weighting helps where it separates" (a conditional positive) vs. "most of the gain comes from the layer" (a controlled finding). The clean comparison will inform this.
- ⏳ Which control to use going forward, after `1a586b1`.
- ⏳ Where is the bottleneck: the VAE's training, the edge score, or the weighting?
