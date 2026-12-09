# Separation Experiments: Can the VAE Tell Real Edges from Injected Ones?

**Why this note:** the VAE-weighted model has not yet beaten the ε = 1 control (same layer, uniform weights) by more than run-to-run noise ([control-analysis.md](control-analysis.md)). So before changing the GCN, we check whether any similarity score separates real from injected edges, and what makes it better.

(An earlier version of this note said the weights don't put real edges above injected ones, based on raw mean $p(u \mid v)$. That comparison was confounded by degree; see "Correction" below.)

Symbols are in [notation.md](notation.md).

---

## The plan (Luis)

Ordered so that the cheap measurements come first and the GCN runs come last.

1. **Raw features vs. VAE, ROC-AUC.** Score each edge by the similarity of its two nodes, once with raw features $x$ and once with the VAE means $\mu$. Then compute the ROC-AUC with real = positive and injected = negative.
2. **AE vs. VAE, ROC-AUC.** Does the variational part (mean + variance, KL term) help separation compared with a deterministic autoencoder? If the AE does better, the KL regularization may be removing useful information.
3. **KL annealing / β.** The objective is $\mathcal L = \mathcal L_{\text{rec}} + \beta\, D_{KL}(q(z \mid x)\,\|\,p(z))$. Try β = 1 (standard), β < 1 (weaker pull to the prior), and annealing (β grows during training). Does weaker or gradual regularization give embeddings that separate edges better?
4. **RBF vs. cosine.** RBF $\exp(-\lVert\mu_u - \mu_v\rVert^2 / 2\sigma^2)$ depends on both direction and length; cosine $\mu_u^\top\mu_v / (\lVert\mu_u\rVert\,\lVert\mu_v\rVert)$ depends only on direction. Which separates better?
5. **Mean-only vs. uncertainty-aware similarity.** For independent Gaussian posteriors,
   $\mathbb E\big[\lVert z_u - z_v\rVert^2\big] = \lVert\mu_u - \mu_v\rVert^2 + \operatorname{tr}(\Sigma_u) + \operatorname{tr}(\Sigma_v)$.
   Does using the variance add useful information?
6. **Temperature and normalization.** In $w_{uv} = \exp(s(u,v)/\tau)$, a high τ makes the weights more uniform and a low τ sharpens the differences. Also check whether weights that differ before normalization become almost the same after it.
7. **Full paired GCN experiments.** $\Delta = A_{\text{VAE-weighted}} - A_{\text{uniform}}$, with the same graph, split and seed for each pair. The goal is to increase the mean $\Delta$, not just the accuracy of both models.

---

## Concepts used

**ROC-AUC.** The probability that a randomly chosen real edge gets a higher score than a randomly chosen injected edge. 0.5 means no better than chance and 1.0 means perfect ranking. It depends only on the order of the scores. So any increasing transformation gives the same AUC: RBF with any σ has the same AUC as $-\lVert\mu_u - \mu_v\rVert$, and so does $\exp(s/\tau)$ for any τ.

**Global vs. per-node AUC.** The global AUC ranks all edges together. The per-node AUC only compares edges into the same node $v$, then averages over the nodes that have both kinds of edges. The softmax in $p(u \mid v)$ only compares neighbors of one node, so the **per-node AUC is the one that limits the weights**. A score can look good globally, for example because high-degree nodes tend to have different distances, and still not help within a node.

**Posterior collapse.** The KL term pulls $q(z \mid x)$ toward the prior $\mathcal N(0, I)$. If it wins, $\mu$ ends up near 0 and carries little information about $x$. Our final KL values (Cora about 0.04, WikiCS 0.006, PubMed 0.001) are **consistent with** collapse but don't prove it. β < 1, KL annealing and free bits are the standard ways to weaken that pull.

---

## Feedback on the plan (Claude)

- **Step 1, what counts as success:** the GCN needs a score that separates, with an AUC clearly above 0.5. "VAE above raw features" isn't required for that. If raw features separate better than $\mu$, that is a finding about the VAE, not a dead end.
- **Report both AUCs** (global and per-node), for the reason above.
- **Step 2:** a real AE is model code, which is ours to write. β = 0 is only a stand-in, because it drops the KL term but still samples $z$.
- **Step 5:** for a fixed node $v$, $\operatorname{tr}(\Sigma_v)$ is the same for all of $v$'s neighbors. Only $\operatorname{tr}(\Sigma_u)$ can change how $v$'s neighbors rank against each other. Open question: is uncertainty about the *neighbor* what we want to penalize?
- **Step 6:** τ can't fix poor ranking, because it doesn't change the AUC. It only changes how strongly an existing ranking is followed. What "normalization" means depends on the layer:
  - in the current mean layer, $p(u \mid v)$ is already normalized per node;
  - in the symmetric-layer plan ([symmetric-vae-layer.md](symmetric-vae-layer.md)), the degree normalization comes on top, and that's where the before/after check matters.
- **Step 7:** compare $\Delta$ with the noise floor (the standard GCN differed by up to about 0.5 pp between identical runs). Choose any settings on validation, never on test.

---

## What's running (2026-12-08)

A diagnostic on nitro covers steps 1, 3 (fixed β only), 4, 5 and 6. It measures only and uses our existing code: `train_vae` (which already has `beta`), `inject_edges`, the split, and `calculate_neighbor_weights`.

- 40% injection; seeds 1–3; all three datasets.
- VAE trained at β = 1, 0.1, 0.01 and 0.
- Scores: RBF and cosine on $x$; RBF and cosine on $\mu$; expected squared distance (step 5).
- For each score: global and per-node ROC-AUC.
- Weight selectivity of the current $p(u \mid v)$ (ε = 0.1) at τ = 0.5, 0.1 and 0.02: the mean of $p(u \mid v)\cdot\deg(v)$ on real vs. injected edges. Both equal 1 when the weights are uniform.

## Results [run]

Script `diag_separation.py` on nitro. It uses the earlier code ($\mu$; uniform ε part), 40% injection, seeds 1–3; values are means over seeds, with a spread of about ±0.01.

**Per-node ROC-AUC** (0.5 = chance):

| Score | Cora | WikiCS | PubMed |
|---|---|---|---|
| Raw $x$, RBF | 0.71 | 0.88 | 0.72 |
| **Raw $x$, cosine** | **0.82** | **0.89** | **0.89** |
| $\mu$, RBF, β = 1 (the model we ran) | 0.59 | 0.78 | 0.66 |
| $\mu$, cosine, β = 1 | 0.61 | 0.75 | 0.71 |
| $\mu$ + variance (step 5), β = 1 | 0.50 | 0.44 | 0.47 |
| $\mu$, RBF / cosine, β = 0.1 | 0.56 / 0.61 | 0.83 / 0.82 | 0.60 / 0.71 |
| $\mu$, RBF / cosine, β = 0.01 | 0.58 / 0.60 | 0.86 / 0.86 | 0.56 / 0.72 |
| $\mu$, RBF / cosine, β = 0 | 0.55 / 0.67 | 0.80 / 0.87 | 0.57 / 0.71 |

Global AUCs show the same pattern, a few points lower.

Observations:
- **Raw features beat the VAE.** Raw-feature cosine separates best on all three datasets. The gap to the best VAE score is large on Cora (0.82 vs 0.67) and PubMed (0.89 vs 0.72), and small on WikiCS (0.89 vs 0.87).
- **The model we ran is among the weakest settings.** RBF on $\mu$ at β = 1 is near the bottom on every dataset.
- **Smaller β helps clearly only on WikiCS** (0.78 → 0.86). On Cora and PubMed there's no clear gain, and RBF on $\mu$ gets worse.
- **Cosine on $\mu$ is the most stable VAE score across β.**
- **The variance term is at or below chance at β = 1.** It only stops hurting at β = 0.01, and then only on WikiCS.

**Selectivity of $p(u \mid v)$** (ε = 0.1, β = 1): mean $p(u \mid v)\cdot\deg(v)$ on real / injected edges. Both equal 1.0 when the weights are uniform.

| τ | Cora | WikiCS | PubMed |
|---|---|---|---|
| 0.5 (what we ran) | 1.02 / 0.96 | 1.04 / 0.90 | 1.02 / 0.95 |
| 0.1 | 1.05 / 0.86 | 1.15 / 0.63 | 1.08 / 0.81 |
| 0.02 | 1.10 / 0.76 | 1.26 / 0.36 | 1.14 / 0.64 |

At τ = 0.5, injected edges get only 4–10% less than a uniform share. A smaller τ makes the weights much more selective without changing the ranking.

**Correction.** Real edges get more weight than injected ones in every setting once degree is taken into account.
- The earlier comparison used raw mean $p(u \mid v)$ (Cora 0.18 / 0.19; injected higher on WikiCS and PubMed). That was likely confounded by degree: $p(u \mid v) \approx 1/\deg(v)$, real edges cluster at high-degree nodes, and injected edges land on random nodes.
- Corrected statement: the weights rank real edges above injected ones, but weakly (per-node AUC 0.59–0.78), and at τ = 0.5 they stay close to uniform.

**VAE vs predict-the-average baseline:** VAE reconstruction is worse than a constant on all three datasets (details in [vae-explained.md](vae-explained.md) §5).

**Not tested here:** GCN accuracy (step 7), the AE (step 2), KL annealing (step 3), other injection rates.

---

## Decision (Luis, 2026-12-08)

- **The method stays VAE-guided.** Raw-feature cosine is **not** adopted as the method. It is the **separation benchmark** the VAE should reach or beat: per-node AUC 0.82 / 0.89 / 0.89.
- Options discussed for making the VAE useful (which to try is ours):
  1. **Make $\mu$ informative**, then use cosine on $\mu$: a likelihood that fits the data, collapse fixes, more training steps ([vae-explained.md](vae-explained.md) §8).
  2. **Score edges with the VAE's own probabilistic model**, e.g. how well one node's latent code explains the other's features under the decoder, $p(x_v \mid z_u)$. This needs a decoder that has learned something.
  3. **Use the VAE uncertainty**, once $\sigma$ is no longer ≈ 1.
  4. **Combine raw $x$ and the VAE.** We'd have to argue that the VAE still guides the weights.
- **Workflow:** each VAE variant we write gets the separation diagnostic first (reconstruction vs baseline, per-node AUC, selectivity). Only a variant close to the benchmark goes to full paired GCN runs, with a control that matches the layer after `1a586b1`.

---

## Decisions

- ✅ Stay VAE-guided; raw-feature cosine is the benchmark, not the method (Luis).
- ⏳ Which VAE change to try first (options 1–4 above).
- ⏳ Whether to write a plain AE for step 2, and KL annealing for step 3 (ours to write).
- ⏳ Whether the variance enters the weights (step 5).
- ⏳ The τ range to tune, and the control for the symmetric layer (step 7).
