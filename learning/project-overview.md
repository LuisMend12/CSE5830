# Project Overview (as of 2026-12-08)

A snapshot of the whole project in one place: what it is, what we built, what we ran, what we know, and what's still open. The details live in the other notes; this file links to them. Symbols are defined in [notation.md](notation.md).

Tags, as on the slides: **[README]** = our proposal/plan, **[code]** = read from the implementation, **[run]** = numbers from our nitro runs.

---

## 1. The question

**Research question:** Can VAE-guided probabilistic neighbor weighting make a GCN more robust to artificially injected edges?

**Hypothesis:** VAE embeddings give lower weights to fake edges and higher weights to real ones, so the weighted GCN keeps more accuracy than a standard GCN as edges are injected.

**What counts as evidence for the VAE:** the VAE-weighted model has to beat the **same layer with uniform weights** (the ε = 1 control), paired by seed, by more than run-to-run noise. Beating the standard GCN isn't enough, because the control already does that (see §5).

---

## 2. The pipeline [code]

| Step | What goes in | What comes out | Trained or frozen | Code |
|---|---|---|---|---|
| 1. VAE | node features $x_v$ | posterior mean $\mu_v$ (used as $z_v$) | trained first (Adam 1e-3, 200 epochs), then **frozen** | [models/vae.py](../models/vae.py) |
| 2. Similarity | $\mu_v, \mu_u$ for each edge | $s(v,u) = \exp(-d_{vu}^2/2\sigma^2)$, $\sigma$ = mean edge distance | computed, no parameters | [models/weighted_gcn.py](../models/weighted_gcn.py) `calculate_neighbor_weights` |
| 3. Weights | $s(v,u)$ over $\mathcal{N}(v)$ | $p(u \mid v) = (1-\epsilon)\,\text{softmax}(s/\tau) + \epsilon/\lvert\mathcal{N}(v)\rvert$ | computed; τ = 0.5, ε = 0.1 fixed | same function |
| 4. Weighted GCN | $x_v$, edges, $p(u \mid v)$ | class logits | **trained** (Adam lr 0.01, wd 5e-4, early stop on val., patience 50) | `WeightedGCNLayer`, `WeightedGCN` |

- Weighted layer: $h_v' = W_{self} h_v + W_{nbr} \sum_u p(u \mid v)\, h_u$ (no bias). Since $p(u \mid v)$ sums to 1 over $v$'s neighbors, this is a weighted **mean**.
- Baseline: `StandardGCN` ([models/standard_gcn.py](../models/standard_gcn.py)), two PyG `GCNConv` layers with symmetric normalization $1/\sqrt{(d_v+1)(d_u+1)}$.
- It **is** a VAE (reparameterization + KL loss), but only $\mu$ is used afterward; the variance is discarded.
- Data handling: stratified 60/20/20 split (seed 42) in [utils/custom_split.py](../utils/custom_split.py); random non-edge injection in [utils/graph_utils.py](../utils/graph_utils.py) `inject_edges`; training loop in [utils/evaluation.py](../utils/evaluation.py).

---

> **Code changed after these runs** (Laurin, commit `1a586b1` "added sampling", 2026-12-08):
> - The experiment now uses **one sampled** $z = \mu + \sigma\odot\varepsilon$ per node, instead of $\mu$.
> - The ε-part of $p(u \mid v)$ is no longer uniform. It is now $1/\sqrt{d_u d_v}$, normalized over $v$'s neighbors, so ε = 1 gives degree-based weights.
>
> All results in §4–§5 and the running diagnostics use the **earlier** code ($\mu$, uniform ε-part). Their meaning for the new code hasn't been checked. In particular, ε = 1 under the new code is no longer the uniform control.

## 3. Proposal vs. implementation

| | Proposal [README] | Implementation [code]/[run] |
|---|---|---|
| Embedding model | Autoencoder | VAE 1433→256→64, MSE + KL; frozen mean μ |
| Similarity | Cosine | RBF on Euclidean distance |
| τ, ε | Tuned on validation | Fixed τ = 0.5, ε = 0.1 (tuning now running, §6) |
| Weighted layer | Self-loop handled separately | Separate self/neighbor linear maps, no bias |
| Split | Public 140/500/1000 | Stratified 60/20/20 |
| Injection rates | 0/10/20/40% | 0–100% in steps of 10% |
| Datasets | Cora (+ CiteSeer) | Cora, WikiCS, PubMed |
| Ablation | Without importance correction | Not defined; ε = 1 control added instead |
| Metrics | Accuracy, drop, training time | Accuracy, drop; time not measured |

This table is also the slide "From Proposal to Implementation". **Why** each change was made is ours to write.

---

## 4. What we ran [run]

All on nitro (GPU), trained from scratch, 5 seeds; the same seed gives the same injected edges for every model.

Test accuracy (%), mean over seeds, clean → 100% injected:

| Dataset | Standard GCN | Same layer, ε = 1 (control) | Same layer, ε = 0.1 (VAE-weighted) |
|---|---|---|---|
| Cora | 88.8 → 78.5 | 88.4 → 81.5 | 88.6 → 82.3 |
| WikiCS | 81.6 → 63.9 | 84.6 → 81.7 | 84.6 → 81.6 |
| PubMed | 88.1 → 79.1 | 89.7 → 88.4 | 89.7 → 88.6 |

- Paired ε = 0.1 − ε = 1, largest gap at any rate: Cora 1.2 pp (sign flips), WikiCS 0.4 pp, PubMed 0.2 pp.
- Noise floor: the standard GCN rerun with identical code differed by 0 (Cora), ≤ 0.5 pp (WikiCS), ≤ 0.25 pp (PubMed).
- Separation (40% injection, seeds 1–3, per-node ROC-AUC): RBF on VAE $\mu$ (what we ran) 0.59 / 0.78 / 0.66; cosine on raw $x$ 0.82 / 0.89 / 0.89 (Cora / WikiCS / PubMed). Details: [separation-experiments.md](separation-experiments.md).
- VAE reconstruction is worse than predicting the average feature vector on all three datasets ([vae-explained.md](vae-explained.md)).
- Hyperparameter tuning (2026-12-08): tuned VAE-weighted model beats its control on WikiCS by +0.7 to +1.0 pp from 40% injection up, on 5/5 seeds; Cora is mixed, PubMed ≈ 0.
- Structural baselines (2026-12-09): common neighbors / Adamic–Adar reach per-node AUC 0.71 / 0.91 / 0.57 (Cora / WikiCS / PubMed), so structure beats features only on WikiCS ([vgae.md](vgae.md)).
- Decoder-variance sweep (2026-12-09): a smaller σ_x² makes the WikiCS VAE learn and adds about +0.1 to +0.15 pp; no gain on Cora or PubMed, and PubMed stays collapsed ([vae-optimization.md](vae-optimization.md)).
- VAE final KL: Cora ~0.04, WikiCS ~0.006, PubMed ~0.001.

Raw outputs: `results/server_2026-12-07_multi/`, `results/server_2026-12-07_multi_eps1/` (local, not committed).

---

## 5. What we know vs. what we suspect

**Observed:**
- Both weighted-layer models lose much less accuracy than the standard GCN on WikiCS and PubMed, and at high rates on Cora.
- The ε = 1 control (no VAE effect) shows the same gain. Paired by seed, the VAE weighting changes accuracy by about as much as run-to-run noise, with no consistent sign.
- The weights rank real edges above injected ones, but weakly, and at τ = 0.5 they stay close to uniform. (An earlier version said the opposite, based on raw mean weights confounded by degree.)
- Raw-feature cosine separates real from injected edges better than any VAE score tried. Decision (Luis): the method stays VAE-guided, with raw-feature cosine as the benchmark to reach.

**Hypotheses (not established):**
- **H1:** in the tested setting, the VAE weighting adds about nothing.
- **H2:** the gain over the standard GCN comes from the layer (mean aggregation + separate self map), not from the weights. Which part of the layer is untested.
- The small KL is **consistent with** posterior collapse ($\mu$ carries little information), but that isn't proven.

Details and code trace: [control-analysis.md](control-analysis.md).

---

## 6. In progress

- **Hyperparameter tuning (hyperopt, TPE): done (2026-12-08).**
  - **Search:** τ, ε, lr, weight decay, dropout and hidden size; 100 trials per model and dataset.
  - **Selection and evaluation:** chosen on **validation** accuracy (40% injection, seed 1), then evaluated on 5 seeds × 7 rates with the ε = 1 control.
  - **Result:** tuned VAE-weighted minus control is +0.7 to +1.0 pp on WikiCS from 40% injection up (5/5 seeds); Cora is mixed; PubMed ≈ 0.
  - **Caveats:** the control isn't tuned on its own, and seed 1 is used for both tuning and evaluation.
  - `utils/evaluation.py` gained `return_val_accuracy=True` (merged via PR #10).
- **Decoder-variance sweep: done (2026-12-09).** See §4 and [vae-optimization.md](vae-optimization.md).
- **Clean comparison: running (2026-12-09).** Six models, each tuned with 100 trials on selection seed 101 and evaluated on seeds 1–5: standard GCN, uniform control (tuned on its own), VAE at σ_x² = 0.5 and 0.002, and Adamic–Adar and raw-feature cosine baselines in the same layer. See [clean-comparison.md](clean-comparison.md).
- **VGAE (graph structure): design stage.** See [vgae.md](vgae.md).
- **Symmetric VAE layer** (Luis's proposal): keep the VAE in every model and give VAE edge weights to a `GCNConv`-style layer, so only the weights differ from the standard GCN. First draft reviewed; with bandwidth 1.0 nearly all weights are ≈ 1 (the model reduces to the standard GCN). See [symmetric-vae-layer.md](symmetric-vae-layer.md).

---

## 7. Open decisions (ours)

1. **Build checkpoint for the symmetric layer:** the formula for $e_{u,v}$ (which VAE quantity, its scale, symmetric or not) and a control that keeps the VAE but removes its information.
2. **Making the weights separate real from injected edges.** Plan and running diagnostic in [separation-experiments.md](separation-experiments.md). Directions to test, not decided:
   - measure separation first (e.g. ROC-AUC of $s(v,u)$, real vs injected) for μ, raw features, and a plain AE;
   - address collapse (KL annealing, β < 1, free bits, a likelihood that fits the features);
   - similarity choice (RBF vs cosine) and how σ is computed;
   - τ small enough for the weights to be selective;
   - whether the VAE variance should play a role.
3. **"Importance correction" ablation:** define it or drop it from the plan.
4. **How to frame the results** in the report and talk (H1/H2 are hypotheses until tested).

---

## 8. Deliverables still open

- Slides: TODO boxes (takeaways, why-changed, method step explanations, Limitations, Conclusion, References, AI-use acknowledgment). The Step 1 slide says "cosine similarity", but the code uses RBF.
- Final report due Dec 16.
- AI-use acknowledgment: written by us, must be accurate.

---

## Where to read more

| Topic | Note |
|---|---|
| Class concepts behind each step | [concepts.md](concepts.md) |
| The control and the layer difference | [control-analysis.md](control-analysis.md) |
| Symmetric layer proposal and draft review | [symmetric-vae-layer.md](symmetric-vae-layer.md) |
| Analysis so far: evidence, bottlenecks, ways to improve | [analysis-so-far.md](analysis-so-far.md) |
| Do VAE similarities separate real from injected edges? | [separation-experiments.md](separation-experiments.md) |
| VAE explained / how to optimize it | [vae-explained.md](vae-explained.md), [vae-optimization.md](vae-optimization.md) |
| Graph structure, VGAE, structural baselines | [vgae.md](vgae.md) |
| Edge trust as a latent variable (extension idea) | [variational-weights.md](variational-weights.md) |
| Original AE plan and hand-offs | [autoencoder-plan.md](autoencoder-plan.md) |
| Symbols | [notation.md](notation.md) |
| Reading | [resources.md](resources.md) |
| Day-by-day history | [log.md](log.md) |
