# Separation Experiments: Can the VAE Tell Real Edges from Injected Ones?

**Why this note:** the VAE-weighted model has not yet beaten the ε = 1 control (same layer, uniform weights) by more than run-to-run noise ([control-analysis.md](control-analysis.md)). One measured reason: the weights don't put real edges above injected ones. Mean $p(u \mid v)$ at 40% injection, seed 1, real / injected: Cora 0.18 / 0.19, WikiCS 0.014 / 0.032, PubMed 0.14 / 0.21. So before changing the GCN, we check whether any similarity score separates real from injected edges, and what makes it better.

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

**Results:** pending; they will be added here.

---

## Decisions

- ⏳ Which similarity and which VAE setting to carry into the GCN (after the results).
- ⏳ Whether to write a plain AE for step 2, and KL annealing for step 3 (ours to write).
- ⏳ Whether the variance enters the weights (step 5).
- ⏳ The τ range to tune, and the control for the symmetric layer (step 7).
