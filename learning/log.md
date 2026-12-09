# Work Log

What has been done on the project, newest first. Each entry records what was done, what was decided, and what is still open. Notes on concepts live in [concepts.md](concepts.md).

**Status key:** ✅ done · 🔄 in progress · ⏳ open decision

---

## 2026-12-09

- ✅ **The real gap: uniform control − standard GCN** ([ablation.md](ablation.md)): clean comparison, +1.5 / +7.3 / +4.8 / +1.7 pp at 40% and +3.7 / +12.0 / +6.8 / +5.5 at 100% (Cora / WikiCS / PubMed / arxiv); it grows with injection. Hypothesis: self-feature dilution in the standard GCN ($1/(\deg+1)$). Corrected an earlier wrong claim (the layer has no bias).
- ✅ **Slides merged** with our edited copy (Background, Probabilistic Model, Step 1, Step 4, setup, Conclusion); 12b takeaway typeset from our notes. ⏳ Formula, Step 4 and Conclusion wording still to check against the code and data.

- ✅ **How the layer handles fake edges at 100%** ([ablation.md](ablation.md)): it doesn't detect them; the uniform control is as robust as VAE weighting. Hypothesis: random neighbors average to a near-constant vector, and the separate self path keeps $v$'s own features. Three checks that would separate the mechanisms.

- ✅ **τ / ε ablation finished** (WikiCS, PubMed added; figure and slide "Ablation Results"; issue #3). Details in [ablation.md](ablation.md).
  - WikiCS: VAE weighting (ε ≤ 0.5, τ ≈ 0.1) is 0.7–0.9 pp above ε = 1. PubMed: τ has no effect; low ε with the σ² = 0.002 VAE costs about 1 pp.
- ✅ **Where the advantage comes from** ([ablation.md](ablation.md)): at 40%, the layer gives +7.7 (WikiCS) and +5.2 pp (PubMed) over a tuned standard GCN, ≈ 0 on Cora; VAE weighting adds +0.7 to +0.9 pp on WikiCS only. Self-path hypothesis and the layer ablation that would test it; what a VGAE could add (part 2 only).

- ✅ **Candidate contributions, part by part** ([analysis-so-far.md](analysis-so-far.md) §8): the layer has the strongest (untuned) evidence; VAE weighting only on WikiCS; the framing stays ours.
- 🔄 **VGAE: we write it, Claude guides.** No VGAE code exists yet. Step-by-step guide (encoder → wrap → training loop → score → weight), API notes and the first open question in [vgae.md](vgae.md).

- 🔄 **τ / ε ablation** (Luis asked; Claude ran it, harness only). 40% injection, seeds 1–5, tuned training settings, both VAEs. Details in [ablation.md](ablation.md).
  - **Cora done:** small τ (0.01–0.03) concentrates the weights and costs about 3–5 pp; the best τ (≈ 0.3) keeps them near uniform. ε changes accuracy by at most about 0.5 pp, inside the seed spread.
  - PubMed and WikiCS running; figure and slide to follow.
- ✅ **Toy-graph illustration** on the Motivation slide (Claude drew it in TikZ): node $v$ with real class-A neighbors and one injected class-B neighbor $u$; ¼ of $v$'s averaged message comes from the wrong class. Redraw it if we want it to be our own.

- ✅ **Effective-neighbor diagnostic** (Claude ran it; measurement only). Details in [analysis-so-far.md](analysis-so-far.md) §6.
  - $N_{\text{eff}}/\deg$ is 0.96–0.99 on Cora and PubMed in every setting: the weights are nearly uniform, and injected edges get about their share of the weight.
  - WikiCS (σ² = 0.002, tuned τ) reaches 0.59: injected edges get 36% of the weight while making up 51% of the neighbors.
- ✅ **Outside plan checked against the code** (§7 of the same note): the loss terms are already on the same per-node scale; some of its numbers were outdated.
- 🔄 **ogbn-arxiv added to the clean comparison** (official split, 30 trials; Luis's choice). Running on nitro. Sparse injection with the same distribution; see [clean-comparison.md](clean-comparison.md).
- 🔄 **Standard VGAE first** (Luis's choice). Ours to write; Claude builds the measurement harness and runs it. Plan in [vgae.md](vgae.md).
- ✅ **Codex review of slides and issues applied:** structural "bar" corrected (best structural 0.71 / 0.91 / 0.84 vs best overall 0.82 / 0.91 / 0.89); PubMed reconstruction wording; the layer claim made a hypothesis; τ bound vs measured selectivity; formula scoped to before `1a586b1`; decisions and interpretations moved to TODO boxes.

- ✅ **New note: [analysis-so-far.md](analysis-so-far.md)** (Luis asked to analyze what we have; Claude summarized it, labeling observed vs hypothesis).
  - **Approach and evidence:** the current approach and an evidence table with strength ratings.
  - **Bottleneck chain (hypothesis):** the VAE barely learns → weak separation → near-uniform weights → gain ≈ control. The VAE helps only where it separates (WikiCS).
  - **Improvements ranked by evidence:** A make the VAE learn; B sharper weights; C VGAE with features + structure; D probabilistic edge scores; E rigor and controls.
  - ⏳ **Open:** what to fix first, framing, which control, where the bottleneck is (ours).

- 🔄 **Clean comparison launched** (Luis asked for more results; Claude set it up and is running it on nitro; earlier code). New note: [clean-comparison.md](clean-comparison.md).
  - **Models (same seeds, split, edges):** standard GCN, uniform control, VAE σ_x² = 0.5, VAE σ_x² = 0.002, Adamic–Adar and raw-feature cosine baselines in the same layer.
  - **Tuning:** 100 hyperopt trials per model on validation accuracy, using a **separate selection seed (101)**. The uniform control is **tuned on its own**.
  - **Evaluation:** seeds 1–5 × 7 rates.
  - **Fixes:** this removes two caveats of the earlier tuning (shared seed 1; untuned control).
  - Results pending.

- ✅ **Codex review of the learning notes and issues #3–#5; fixes applied** (Luis + Claude). No wrong numbers: the separation, structural, tuning, variance-sweep and reconstruction values all match the raw data. Fixes:
  - "direct evidence of collapse" → consistent with collapse but not established (vae-explained.md, this log, issue #4 comment edited);
  - the σ_x² ↔ β equivalence is about having the same minimizers, not identical Adam trajectories;
  - the reconstruction table now says both rows are on training nodes;
  - stale "in progress" items in project-overview.md updated;
  - PyG `kl_loss` described exactly (mean over nodes of the sum over dimensions in 2.6.1; the example adds an extra `1/num_nodes`; `logstd` vs our `logvar`);
  - the noise-aware posterior formula written out, with the unit caveat (per-pair Bernoulli vs per-pair selection probability) and the known-attacker assumption;
  - free bits wording (no gradient below λ, not zero cost).

- ✅ **Reframed research question** (Luis), added to [vgae.md](vgae.md): *how can we learn which observed edges are trustworthy when some are fake and we don't know which?* It's a mix of noisy labels, latent-variable models and representation learning. The five noisy-graph strategies are candidate answers; which to implement first is still to be evaluated.
  - ⏳ **Open:** the ranking or combination of strategies (ours).

- ✅ **Decision (Luis): use graph structure (VGAE direction).** Added "Training on a noisy graph" to [vgae.md](vgae.md) (Luis asked how; Claude explained the options).
  - **Five strategies:** low capacity + early stopping; out-of-fold scoring; a noise-aware mixture likelihood with posterior edge trust (EM; links to #8); iterative reweighting / small-loss; protecting the encoder (MLP encoder, DropEdge).
  - **Selection protocol:** injected-edge labels are for analysis only. Select on validation-node accuracy or held-out edge reconstruction, with a separate injection seed.
  - **Experiment outline:** compare standard GCN, uniform control, a structural baseline in the GCN (Adamic–Adar / Jaccard), the feature VAE, and the VGAE.
  - Slides updated.
  - ⏳ **Open:** strategy, encoder, edge score, selection signal (ours).

- ✅ **New note: [vgae.md](vgae.md)** (Luis asked to train the VAE on structure, or switch to a VGAE). Claude did not write the model, because it is graded method code. The note covers the two options, the VGAE equations and PyG API, the traps (training on the noisy graph, memorizing observed edges, mandatory structural baselines), and the open decisions.
- ✅ **Structural-baseline diagnostic** (run by Claude on nitro; observed noisy graph; seeds 1–3; rates 10/40/100%). Per-node AUC at 40%:

  | | Cora | WikiCS | PubMed |
  |---|---|---|---|
  | Common neighbors / Adamic–Adar | 0.71 | 0.91 | 0.57 |
  | Raw-feature cosine | 0.82 | 0.89 | 0.89 |

  Structure is the best signal on WikiCS and weaker than features on Cora and PubMed. On PubMed, preferential attachment reaches 0.84, likely because of how edges are injected. The rate barely matters. Best structural score 0.71 / 0.91 / 0.84; best overall (incl. raw cosine) 0.82 / 0.91 / 0.89 *(corrected 2026-12-09; the earlier "bar for a structure-aware model" mixed the two)*. Tables in vgae.md.
  - ⏳ **Open:** VGAE design (features + structure?, training graph, memorization, edge score, replaces or complements the VAE). Ours to decide and write.

- ✅ **Decoder-variance sweep** (Luis asked; Claude ran it on nitro with the existing code via the equivalence β = 2σ_x²).
  - **Setup:** σ_x² from 0.5 (current) down to 0.001; tuned weighted settings; 5 seeds × 7 rates; advantage over the ε = 1 control, selected on validation.
  - **Chosen by validation:** Cora 0.5 (no change); WikiCS 0.001–0.002, which adds about +0.1 to +0.15 pp on average (+0.2 to +0.3 pp at ≥ 40%); PubMed shows no effect.
  - **WikiCS VAE learns** at small σ_x²: reconstruction 0.80 vs baseline 1.84, 64 active units, AUC 0.87.
  - **PubMed stays fully collapsed** at every value (0 active units).
  - Tables in [vae-optimization.md](vae-optimization.md). Slides updated.
  - ⏳ **Open:** retune τ at the new σ_x² on WikiCS; more steps and a better-fitting likelihood for Cora and PubMed (ours).

## 2026-12-08

- ✅ **New note: [vae-optimization.md](vae-optimization.md)** (Luis asked; Claude explained). Covers:
  - a scoreboard: reconstruction vs. average baseline → separation AUC → paired Δ;
  - what to log, with a symptom → cause → lever table;
  - the levers: likelihood (Bernoulli, learned variance, feature scale), collapse (β, annealing, cyclical, free bits), optimization (steps vs epochs, held-out stopping), capacity and denoising, training data, use of μ (cosine, PCA baseline, τ), probabilistic scores (decoder likelihood, uncertainty, posterior divergence);
  - a protocol: separate injection seed for selection, ≥ 3 seeds, report every variant.
  From our logs: the Cora loss is still falling at epoch 200 while the KL shrinks, so the model is both undertrained and collapsing.
  - ⏳ **Open:** likelihood per dataset, annealing vs free bits, VAE on all nodes, order of levers (ours).
- ✅ **Hyperparameter tuning finished** (hyperopt TPE, 100 trials per model and dataset; earlier code). Tuned VAE-weighted minus control (paired, test): WikiCS +0.7 to +1.0 pp from 40% up, winning on 5/5 seeds; Cora mixed; PubMed ≈ 0. Tuned τ / ε: Cora 0.36 / 0.31, WikiCS 0.11 / 0.43, PubMed 0.077 / 0.89. Caveats: the control isn't tuned on its own; seed 1 is used for both tuning and evaluation. Added to the slides (two "Results After Tuning" slides).

- ✅ **Separation diagnostic results** (run by Claude on nitro; earlier code, 40% injection, seeds 1–3). Per-node ROC-AUC, Cora / WikiCS / PubMed: cosine on raw $x$ 0.82 / 0.89 / 0.89; RBF on $\mu$ at β = 1 (what we ran) 0.59 / 0.78 / 0.66; best VAE score 0.67 / 0.87 / 0.72. Smaller β clearly helps only on WikiCS. The variance-aware distance is at or below chance at β = 1. At τ = 0.5 the weights stay close to uniform. Full tables in [separation-experiments.md](separation-experiments.md).
  - **Correction:** earlier entries said injected edges get a higher mean weight. That comparison was likely confounded by degree. Normalized by degree, real > injected in every setting, but weakly. Fixed in control-analysis.md, project-overview.md and separation-experiments.md; older log entries are left as written.
  - **VAE vs predict-the-average baseline:** reconstruction is worse than a constant on all three datasets (Cora 17.82 vs 17.22, WikiCS 2.01 vs 1.84, PubMed 0.346 vs 0.153), with KL ≈ 0. Both are on training nodes. This is consistent with collapse but doesn't establish it; the run is also undertrained (only 200 gradient steps). *(Wording corrected after the Codex review, 2026-12-09.)*
- ✅ **New note: [vae-explained.md](vae-explained.md)** (Luis asked; Claude explained). Covers the VAE model, encoder, ELBO, the implicit $\sigma_x^2 = 1/2$ in MSE, what our VAE learned, why even a working VAE may not beat raw $x$, and levers A–G.
- ✅ **Decision (Luis): the method stays VAE-guided.** Luis first chose to switch to raw-feature cosine, then reversed that the same day. Raw-feature cosine is the separation benchmark the VAE should reach, not the method. Options are in separation-experiments.md.
  - ⏳ **Open:** which VAE change to try first. Ours to write; Claude reruns the separation diagnostic on each variant.

- 🔄 **New note: [separation-experiments.md](separation-experiments.md)** (Luis's 7-step plan; Claude added concepts and feedback). The plan checks whether VAE similarities separate real from injected edges before changing the GCN: raw x vs μ AUC, AE vs VAE, β / KL annealing, RBF vs cosine, variance-aware distance, τ and normalization, then paired GCN runs. Feedback: report per-node AUC as well as global (the softmax only compares one node's neighbors); τ can't change AUC; β = 0 isn't a real AE. A diagnostic for steps 1, 3 (fixed β), 4, 5, 6 is running on nitro (measurement only, existing code); results pending.
  - ⏳ **Open:** which similarity and VAE setting to carry forward; whether to write an AE and KL annealing (ours).
  - Added to issues #5 (plan + running diagnostic), #4 (β / KL annealing; sampling change) and #3 (Laurin's `1a586b1`: sampled $z$ and degree-weighted ε-term, so ε = 1 is no longer the uniform control). Slides: new "Next Step: Do VAE Similarities Separate Real from Injected Edges?" after Analysis, and a [code] line on the proposal-vs-implementation slide about `1a586b1`.

- ✅ **New note: [project-overview.md](project-overview.md)** (Luis asked; Claude wrote). One-page snapshot: pipeline with what's trained vs frozen, proposal vs implementation, results so far, what's observed vs hypothesized, work in progress (hyperopt tuning, symmetric layer), open decisions, and remaining deliverables. No new results; it summarizes the other notes.
- ✅ **Slides: new "From Proposal to Implementation: What Changed" slide** after Experimental Setup (Luis asked). Factual table [README] vs [code]/[run]; the reasons for each change are a TODO for us.
- 🔄 **Hyperparameter tuning with hyperopt (TPE)** (Luis asked; Claude set up and is running it on nitro). Search over τ, ε, lr, weight decay, dropout, hidden size; 100 trials per model per dataset, selected on validation accuracy; then 5 seeds × 7 rates with the ε = 1 control. `utils/evaluation.py` gained `return_val_accuracy` (uncommitted).
- 🔄 **First draft of the symmetric VAE layer** (Luis wrote; Claude reviewed). RBF on squared μ distance with bandwidth 1.0, fed into 2 `GCNConv` layers. The draft and 7 review points are in [symmetric-vae-layer.md](symmetric-vae-layer.md). The key one: with the tiny KL, bandwidth 1.0 may make every weight ≈ 1, i.e. the standard GCN. Also: `forward` expects edge weights but the loop passes μ; name clash with `WeightedGCN`; double log-softmax; hardcoded dropout. Fixes are ours. Diagnostic on nitro (draft code as written, frozen μ, seeds 1–5): with bandwidth 1.0, the median weight is 0.992 (Cora), 0.999 (WikiCS) and 0.9996 (PubMed); 95% of weights are within ~3% of 1 on Cora and within 0.3% on WikiCS/PubMed; real and injected edges get almost the same weight. So, as drafted, the model reduces to (almost) the standard GCN. Table in the note. Choosing the scale is ours.
  - Added to the slides (new slide "Next Step: VAE Edge Weights in a Symmetric Layer", after Analysis: PyG formula, the draft weight [draft], the diagnostic table [run], TODO for our interpretation) and to issues #3 (draft + diagnostic + checklist) and #4 (μ sizes; consistent with collapse, not proof).
- ✅ **Codex review of the new learning notes; fixes applied** (Luis + Claude). PyG `GCNConv` formula, self-loop fill value, example numbers and code pointers verified against the installed source and code. Fixes: the $\hat d_v = 2$ consequence of using $p(u \mid v)$ as edge weights is now stated (it followed from the note's own formulas), with the design question kept open; "specificity"/"balance" and the purpose of similarity weighting are labeled as motivation; spectral claims now state their conditions (no isolated nodes; $[-1,1]$ in general, $(-1,1]$ with self-loops); layer symbols added to notation.md.
- ✅ **Added to symmetric-vae-layer.md: "How we'll know whether the VAE is doing the work"** (Luis asked). No new evidence yet: model code unchanged since the ε = 1 runs, nothing new run. The answer needs the symmetric VAE model, its control (embeddings with information removed) and the standard GCN on the same seeds; the paired VAE-minus-control gap has to exceed run-to-run variation (about 0.5 pp).
- ✅ **New note: [symmetric-vae-layer.md](symmetric-vae-layer.md)** (Luis proposed the design; Claude wrote up concepts and API). Idea: keep the VAE in every model and use a symmetric `GCNConv`-style layer with VAE-derived edge weights, so that only the weights differ from the standard GCN (#3). The note covers degree down-weighting, why stability isn't the difference (the mean and symmetric normalizations have the same eigenvalues), the asymmetry of $p(u \mid v)$, PyG's `GCNConv` edge-weight formula, where the embeddings already reach `forward`, and the pieces to write.
  - ⏳ **Build checkpoint:** our formula for $e_{u,v}$ (which VAE quantity, symmetric or not, what $\hat d_v$ becomes), and a control that keeps the VAE but removes its information. Ours to design and write; Claude reviews and runs on nitro.
- ✅ **Added to control-analysis.md: "Why the two layers normalize differently"** (Luis asked; Claude explained). `GCNConv` uses $1/\sqrt{(d_v+1)(d_u+1)}$ from the symmetric normalized adjacency (spectral origin, stable across layers, down-weights hub neighbors). The weighted layer uses only $v$'s neighbors because $p(u \mid v)$ is defined as a distribution over them, which must sum to 1; ε = 1 leaves the uniform distribution (a mean).
  - ⏳ **Open:** new questions 8–9 in the note (how injection changes degrees; which normalization both models should share for #3). Ours to answer.
- ✅ **Codex review of the learning notes and issues; fixes applied** (Luis + Claude). Numbers and code claims verified. Fixed: conclusions had been written as facts ("the advantage comes from the layer", "the weighting adds nothing", what each #5 outcome "points to"). These are now observations plus hypotheses H1/H2 in control-analysis.md, this log, and issues #3, #4, #5. Precision fixes: weights sum to 1 only for nodes with incoming edges; ε = 1 zeroes the learned term only for finite weights; the $e^{2}$ bound is for the softmax part before mixing.
- ✅ **New note: [control-analysis.md](control-analysis.md)** (Luis asked; Claude wrote). It explains what the ε = 1 control is and how `GCNConv` differs from the weighted layer. It includes a code trace confirming the control isolates the layer: the VAE reaches the model only through `(1 - ε) * learned_weights`; ε = 1 zeroes that term (for finite weights); split, injected edges, seeds and training are shared. Observed: ε = 0.1 and ε = 1 are close; the control beats the standard GCN on WikiCS and PubMed. Whether the gain is due to the layer (and which part) or the weighting adds nothing are hypotheses (H1, H2), not established. Only τ = 0.5 was run (the softmax weights of two neighbors differ by at most a factor of $e^{2}$), and run-to-run noise is up to 0.5 pp.
  - ⏳ **Open:** questions 1–7 in the note (whether H1/H2 hold, the test design for #3, τ/ε, consequence for the method, how to read #5). Ours to answer.
- ✅ **Added to control-analysis.md: "Does this mean the VAE method doesn't work?"** (Luis asked; Claude gave feedback on the reasoning). Consistent with the runs but not established: the VAE weighting adds little in the tested setting, and the gain is present without it. Not supported: that a VAE can't help. Only τ = 0.5 was tested, where the weights stay close to uniform. Issues #5 (per-node separation) and #4 (collapse checks) add evidence but aren't decisive alone. The framing for the report is ours to decide.

## 2026-12-07

- ✅ **Codex review of the updated slides; fixes applied** (Luis + Claude). Codex found no number mismatches: all means, standard deviations, paired differences, win counts, weights, KL values and dataset stats match the CSVs and logs. Fixes: WikiCS and PubMed edge counts are now labeled undirected; the table caption went from `\tiny` to `\scriptsize`, with the weight and KL lines moved to the Analysis slide; and the rerun gap is stated without a cause, since "GPU nondeterminism" hadn't been measured.

- ✅ **ε = 1 control on WikiCS and PubMed** (Luis; run by Claude on nitro, GPU 2, from scratch). Same weighted layer with uniform weights $1/|\mathcal{N}(v)|$, otherwise identical to the multi-dataset run below: same seeds, split and injected edges. The launcher got an optional ε argument; with no argument it behaves as before. Run time: WikiCS 10 min, PubMed 14 min.

  ε = 0.1 minus ε = 1, paired by seed (pp), with the number of seeds where ε = 0.1 wins:

  | Dataset | 0% | 10% | 20% | 40% | 100% |
  |---|---|---|---|---|---|
  | Cora (earlier run) | +0.3 (3/5) | 0.0 (2/5) | −0.6 (1/5) | −0.6 (1/5) | +0.8 (4/5) |
  | WikiCS | −0.1 (3/5) | +0.4 (4/5) | −0.1 (3/5) | +0.3 (4/5) | −0.1 (3/5) |
  | PubMed | +0.1 (3/5) | 0.0 (2/5) | +0.1 (4/5) | +0.1 (4/5) | +0.1 (5/5) |

  - ε = 1 minus standard GCN (pp), at 0/10/20/40/100%: WikiCS +3.0 / +6.2 / +8.1 / +11.3 / +17.9; PubMed +1.5 / +3.3 / +4.6 / +6.3 / +9.4. These are almost the same as the ε = 0.1 gaps.
  - **Fact:** on all three datasets, the gap over `GCNConv` is already there with uniform weights. Paired by seed, the VAE weighting changes accuracy by at most 0.4 pp (WikiCS), 0.2 pp (PubMed) and 1.2 pp (Cora) at any rate, with no consistent sign. (What this means for the method is for us to write on the slides.)
  - **Noise floor:** the standard GCN, identical code in both runs, differed by up to 0.5 pp (WikiCS) and 0.25 pp (PubMed) per seed between runs, but by 0 on Cora. So ε differences of that size can't be told apart from run-to-run variation. The cause hasn't been measured; CUDA nondeterminism is a likely candidate (#7).
  - Slides: the "Other Datasets" figure now has the ε = 1 curve on all three panels. The cross-dataset table has a control row and a paired ε = 0.1 − ε = 1 row per dataset. The setup slide says the control ran on all three.
  - Resolves the "ε = 1 control only on Cora" open point in the entry below. Results are in `results/server_2026-12-07_multi_eps1/` locally and are not committed.

- ✅ **Multi-dataset run: Cora, WikiCS, PubMed** (Luis; run by Claude on nitro, GPU 2, from scratch). This uses the **current** model (frozen VAE μ, then RBF weights, then the weighted layer vs `GCNConv`), not the variational extension (#8), which isn't implemented. Settings are identical to `main.py`: rates 0–100% in steps of 10%, seeds 1–5, stratified 60/20/20 split. The repo code is unchanged. The launcher `run_multi.py` only swaps the dataset loader, because the experiment hardcodes `Planetoid` and WikiCS needs `torch_geometric.datasets.WikiCS(is_undirected=True)`. Run time: Cora 1.5 min, WikiCS 9 min, PubMed 14 min. Cora reproduced the earlier run exactly.

  | Dataset | Nodes | Features | Classes | Undirected edges |
  |---|---|---|---|---|
  | Cora | 2,708 | 1,433 (binary) | 7 | 5,278 |
  | WikiCS | 11,701 | 300 (continuous word vectors) | 10 | 215,603 |
  | PubMed | 19,717 | 500 (TF-IDF) | 3 | 44,324 |

  Test accuracy (%), mean ± std over 5 seeds. "Paired" is weighted minus standard in the same seed, followed by the number of seeds where the weighted model wins.

  | Dataset | Model | 0% | 10% | 20% | 40% | 100% |
  |---|---|---|---|---|---|---|
  | Cora | Standard | 88.8 ± 0.5 | 87.7 ± 1.1 | 86.6 ± 1.2 | 83.5 ± 1.5 | 78.5 ± 1.0 |
  | Cora | Weighted | 88.6 ± 0.6 | 86.9 ± 0.6 | 86.0 ± 0.9 | 84.4 ± 1.1 | 82.3 ± 1.3 |
  | Cora | Paired | −0.2 (3/5) | −0.8 (1/5) | −0.6 (1/5) | +0.9 (4/5) | +3.9 (5/5) |
  | WikiCS | Standard | 81.6 ± 0.3 | 77.1 ± 0.5 | 75.1 ± 0.7 | 71.2 ± 0.6 | 63.9 ± 0.8 |
  | WikiCS | Weighted | 84.6 ± 0.3 | 83.7 ± 0.3 | 83.1 ± 0.3 | 82.8 ± 0.6 | 81.6 ± 0.3 |
  | WikiCS | Paired | +2.9 (5/5) | +6.6 (5/5) | +8.0 (5/5) | +11.6 (5/5) | +17.8 (5/5) |
  | PubMed | Standard | 88.1 ± 0.1 | 86.0 ± 0.2 | 84.5 ± 0.2 | 82.4 ± 0.4 | 79.1 ± 0.5 |
  | PubMed | Weighted | 89.7 ± 0.1 | 89.3 ± 0.0 | 89.2 ± 0.2 | 88.8 ± 0.2 | 88.6 ± 0.2 |
  | PubMed | Paired | +1.6 (5/5) | +3.3 (5/5) | +4.7 (5/5) | +6.4 (5/5) | +9.5 (5/5) |

  - Drop vs clean at 100% (pp), standard / weighted: Cora 10.4 / 6.3, WikiCS 17.8 / 2.9, PubMed 9.1 / 1.2.
  - Separation, seed 1 at 40%. Mean similarity real / injected: Cora 0.62 / 0.59, WikiCS 0.66 / 0.50, PubMed 0.62 / 0.57. Mean weight real / injected: Cora 0.18 / 0.19, WikiCS 0.014 / 0.032, PubMed 0.14 / 0.21. Injected edges get a **higher** mean weight on every dataset, even though their similarity is lower.
  - VAE final KL, all 5 seeds: Cora 0.035–0.055, WikiCS 0.006, PubMed 0.001–0.002 (relevant to #4).
  - Slides: new "Other Datasets" figure (`figures/accuracy_by_dataset.pdf`) and the "Test Accuracy Across Datasets" table; the setup slide lists the datasets.
  - ⏳ **Open:**
    - ~~The ε = 1 control was run on **Cora only**.~~ Done for WikiCS and PubMed (see the entry above). On Cora it explained the gain, so on WikiCS and PubMed the gap can't yet be credited to the weighting rather than the layer (#3). The weighted model is also already ahead at 0%.
    - The mean-weight comparison isn't per-node, so it may reflect degree differences. A per-node rank or AUROC (#5) would settle it.
    - Results are in `results/server_2026-12-07_multi/` locally and are not committed.

- 📋 **Code changes needed for the final report (Dec 16).** Codex reviewed the code; Luis + Claude checked the findings against it. This is a list of what to change and why; the code is ours to write. Each item is tracked as a checkbox on a GitHub issue.

  | Priority | Change needed | Issue |
  |---|---|---|
  | **Critical** | Make the comparison fair: only the edge weighting should differ between the models. Right now `GCNConv` is compared against a separate self/neighbor layer without normalization, and the ε = 1 control shows the gain comes from that difference. | #3 |
  | **Critical** | Use the README protocol (public 140/500/1000 split, 0/10/20/40%), or revise the README and justify the change. The code uses 60/20/20 and 0–100%. | #2 |
  | High | Tune τ and ε on validation as the README plans (README.md:51); they are currently fixed at 0.5 / 0.1. | #3 |
  | High | Decide cosine vs RBF and use one consistently. | #3 |
  | High | σ depends on the injected edges; decide whether to fix it independently of them. | #3 |
  | High | Justify MSE as the reconstruction loss for binary bag-of-words features, or compare it with an alternative. | #3 |
  | High | Define the "without importance correction" ablation, then implement it or drop it. | #6 (new) |
  | High | Check whether the VAE has collapsed: latent usage and reconstruction, not just the total KL. | #4 |
  | High | Measure separation directly: per-node rank of injected vs real edge weights, and AUROC of the similarity. | #5 |
  | High | Save the accuracy/degradation plots; `plot_results` only calls `plt.show()`. | #7 (new) |
  | Medium | `boxplot(labels=)` breaks on matplotlib ≥ 3.9. | #7 |
  | Medium | `environment.yml`: add `networkx` (it currently arrives through torch), pin matplotlib, and note the CUDA vs CPU torch index. | #7 |
  | Medium | Save the run configuration next to the result CSVs. | #7 |
  | Low | CUDA determinism isn't enabled. Codex rated this medium; downgraded because the standard GCN reproduced bit-for-bit across both GPU runs. | #7 |
  | — | Edge-count convention (5,278 vs 5,429): state it in the report. | #2 |

- ✅ **First results** (Laurin's code, unchanged; trained from scratch on nitro GPU 2; 5 seeds × 11 rates). Copies are in `results/server_2026-12-07/` (summary, degradation and raw CSVs + run log); `results/` is not committed. Test accuracy (%), mean ± std:

  | Rate | 0% | 10% | 20% | 40% | 100% |
  |---|---|---|---|---|---|
  | Standard GCN | 88.8 ± 0.5 | 87.7 ± 1.1 | 86.6 ± 1.2 | 83.5 ± 1.5 | 78.5 ± 1.0 |
  | Weighted GCN | 88.6 ± 0.6 | 86.9 ± 0.6 | 86.0 ± 0.9 | 84.4 ± 1.1 | 82.3 ± 1.3 |

  - Below about 30% the two curves overlap within one std; at 40% and above the weighted model is ahead.
  - Similarity histograms show real and injected edges overlap heavily.
  - The VAE KL term falls to about 0.035 by epoch 200, a possible sign of posterior collapse.
  - All caveats in the review notes below still apply: architecture differs, 60/20/20 split.
- ✅ Second Codex slide review: all table numbers, drops and paired differences verified against the CSVs. Fixed 2 issues: the weights slide now labels the cosine formula as the README plan and shows the RBF similarity the code actually uses; the setup slide notes that τ and ε were fixed (0.5 / 0.1), not tuned on validation as the README plans.
- ⚠️ **ε = 1 control run** (Luis, with Claude; nitro GPU, 5 seeds × 11 rates, trained from scratch). This is Laurin's `run_experiments` unchanged, called with `epsilon=1.0`, so the same weighted layer uses uniform weights $1/\lvert\mathcal{N}(v)\rvert$ and the VAE has no effect on aggregation. Launcher and results are in `results/server_2026-12-07_eps1/` (not committed). The standard GCN numbers match the first run exactly, so the same seed gives the same splits and injected edges.

  | Test acc. (%) | 0% | 10% | 20% | 40% | 60% | 80% | 100% |
  |---|---|---|---|---|---|---|---|
  | Standard GCN | 88.8 | 87.7 | 86.6 | 83.5 | 81.8 | 80.2 | 78.5 |
  | Same layer, ε = 1 (control) | 88.4 | 86.9 | 86.6 | 85.1 | 84.1 | 82.3 | 81.5 |
  | Same layer, ε = 0.1 (VAE-weighted) | 88.6 | 86.9 | 86.0 | 84.4 | 83.1 | 83.5 | 82.3 |
  | ε = 0.1 − ε = 1, paired (pp) | +0.3 | 0.0 | −0.6 | −0.6 | −1.0 | +1.2 | +0.8 |
  | Seeds where ε = 0.1 wins | 3/5 | 2/5 | 1/5 | 1/5 | 2/5 | 4/5 | 4/5 |

  - **The robustness gain over the standard GCN comes mostly from the layer architecture.** Even with uniform weights, the layer is +1.5 pp ahead at 40% and +3.1 pp at 100%.
  - **The VAE-based weighting adds no consistent effect.** The difference changes sign across rates and is within about one std. This matches the finding that the weights don't separate injected edges from real ones.
  - Possible mechanism (not tested): separate self/neighbor weight matrices and no neighbor normalization may let the model rely more on a node's own features.
  - Slides updated: the results figure now has 3 curves, and the table has the control row and a 100% column.
- ⚠️ **Codex review of code, results and slides** (findings checked by Luis + Claude against the CSVs and run log):
  - **The weights don't down-weight fake edges.** At every rate, injected edges get a slightly *higher* mean weight than real edges (40%: 0.19 vs 0.18). Their RBF similarity is only a little lower (0.59 vs 0.62). Source: `run.log`, "Mean real/fake weight" lines.
  - **Paired by seed** (same seed = same injected edges for both models), weighted − standard in pp, with seeds where weighted wins:

    | Rate | 0% | 10% | 20% | 30% | 40% | 50% | 70% | 90% | 100% |
    |---|---|---|---|---|---|---|---|---|---|
    | Mean diff | −0.2 | −0.8 | −0.6 | +0.8 | +0.9 | +2.0 | +2.9 | +3.6 | +3.9 |
    | Weighted wins | 3/5 | 1/5 | 1/5 | 4/5 | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 |

    The weighted model is ahead in every seed at 50, 70, 90 and 100%. Below 50% the difference is within seed noise, and the 0% "cost" is noise. Both curves are non-monotone between 50% and 80%, and weighted std is high there (about 2 pp).
  - Because the weights don't separate real from fake edges, the gain at high rates may come from the **architecture difference** (separate self/neighbor maps), not from $p(u \mid v)$. This is not yet tested; a same-layer ε=1 control would test it.
  - σ depends on the injected edges (confirmed). The VAE KL ends at 0.035–0.055 in every seed: a risk of posterior collapse, not proof. No test leakage into the VAE (it is fit on training nodes only).
  - Slide fixes applied: the table slide is retitled "Test Accuracy and Drop Relative to Clean"; the caption now says RBF similarity, not cosine; the setup slide flags the rate and edge-count differences from the README; and an interpretation hint written by Claude was removed from a TODO box. Codex's claim that the table didn't match the CSV was wrong (83.54 → 83.5, 84.43 → 84.4).
- ✅ Slides updated: setup facts tagged `[code]`, results figure, results table, and the similarity/weight histograms tagged `[run]`. The interpretation TODOs are still ours to write.

- ✅ **First full implementation (Laurin)** in commits `fb22f57` (Dec 5) and `9531cc4` (Dec 7). Run it with `python main.py`. The code lives in `models/`, `utils/`, and `experiments/`, not the `src/`/`scripts/` layout from the plan.

  | Part | File | What it does |
  |---|---|---|
  | Embeddings | `models/vae.py` | VAE: one 256-unit hidden layer, latent size 64, MSE reconstruction loss + KL (β=1), 200 full-batch epochs (lr 1e-3). Trained on **training-node features only**, then all nodes are encoded. The frozen embedding is the posterior mean μ. |
  | Neighbor score | `models/weighted_gcn.py` | Euclidean distance turned into a similarity, $\exp(-d^2/2\sigma^2)$, with σ = mean distance over the current edges. This replaces cosine, which is commented out. |
  | Weights $p(u \mid v)$ | `models/weighted_gcn.py` | Softmax of similarity/τ over each node's neighbors, mixed with ε · 1/degree. Same form as the README. τ=0.5, ε=0.1. |
  | Weighted GCN | `models/weighted_gcn.py` | Two layers. Each layer applies one linear map to the node itself and a separate one to its neighbors, then sums the weighted neighbor messages. No normalization, no bias. |
  | Baseline GCN | `models/standard_gcn.py` | Two layers of PyG `GCNConv`. |
  | Edge injection | `utils/graph_utils.py` | Base count = **5278** unique undirected edges. Adds random non-edges in both directions, with no duplicates or self-loops, and labels each edge real (0) or fake (1). |
  | Split | `utils/custom_split.py` | **Custom stratified 60/20/20** split (seed 42). |
  | Training / evaluation | `utils/evaluation.py`, `experiments/robustness_experiment.py` | Adam, up to 200 epochs, early stopping on validation accuracy (patience 50). Reports test accuracy of the best-validation model. 5 seeds × 11 injection rates (0, 0.1, …, 1.0). Writes CSVs and plots to `results/`. |
  | Similarity plots | `utils/cosine_similarity.py` | Plots similarity on real vs fake edges (first seed only). It uses the distance-based similarity despite the file name. |

- ⏳ **Review notes on the implementation** (Luis + Claude, from reading the code; it hasn't been run yet). These need discussing before the presentation and report:
  1. **The comparison isn't controlled.** The baseline (`GCNConv`: degree normalization, bias) and the weighted model (separate self/neighbor maps, no normalization, no bias) differ in architecture, not only in the weighting. An accuracy gap could come from either. One option is a control that uses the same weighted layer with uniform weights (ε=1).
  2. **The split differs from the README.** The README says the public 140/500/1000 split; the code uses 60/20/20. With many more labels, the GCN may depend less on edges, which can hide the effect of fake edges.
  3. **Distance instead of cosine.** This changes the method from the README.
     - σ is recomputed from the current edge set, including fake edges, so the similarity scale changes with the injection rate.
     - Similarities lie in (0, 1], so with τ=0.5 the softmax inputs span at most 0–2. A neighbor can be down-weighted by at most about $e^2 \approx 7\times$ relative to the most similar one.
  4. **Choices the code makes that were open decisions:** VAE (not a plain autoencoder); MSE on binary features (see [concepts.md](concepts.md) §3); 5278 as the edge-count base; VAE trained on training nodes only; injection rates up to 100% (the README says 0/10/20/40%).
  5. **The ablation without importance correction isn't implemented.** Only two models are compared.
  6. The code isn't linked to issues #2–#5. Close them, or remap them to the new layout.

## 2026-12-05

- 🔄 **Final presentation (Dec 7/9):** structure-only Beamer skeleton in [`presentation/final_slides.tex`](../presentation/final_slides.tex), with 18 slides plus 2 backup slides. The orange TODO boxes hold the prompts for the content we write; the syllabus doesn't allow AI to write final output. It still needs results, since `src/` is empty.

## 2026-12-04

- ✅ Reviewed the notes with Codex and fixed 8 wording/accuracy issues: edge-count conventions, latent-space geometry stated as an assumption, VAE smoothness as intended effect, BP vs GCN distinction, CRF as related model, cosine zero-vector case, README decisions wording. Codex's "garbled characters" finding was a false positive (files are valid UTF-8).
- ✅ Split the autoencoder work into 4 parts ([autoencoder-plan.md](autoencoder-plan.md)) and opened GitHub issues #2 (data loader), #3 (model and loss), #4 (training and freezing), #5 (embedding check). They're unassigned; pick one up by assigning yourself.
- ✅ Added [concepts.md](concepts.md): the CSE 5830 concepts each part of the project needs (lecture pages + MIT readings).
- ✅ Added [resources.md](resources.md): MIT OCW readings first, then course files.
- 🔄 **Autoencoder design** (Luis): working out the encoder/decoder, the size of $z_v$, the reconstruction loss, which nodes to train on, and when to stop. Nothing is written in `src/` yet.

## 2026-12-02

- ✅ Project setup:
  - [`environment.yml`](../environment.yml): conda env `cse5830` with Python 3.11, CPU PyTorch 2.5.1, and PyG 2.6.1. Create it with `conda env create -f environment.yml`.
  - Folder layout: `src/` (model code), `scripts/`, `results/`, and `data/`. `data/` and `results/` are not committed.
  - [`scripts/download_data.py`](../scripts/download_data.py): downloads Cora. Run `conda run -n cse5830 python scripts/download_data.py`.
- ✅ Checked Cora: 2708 nodes, 1433 features, 7 classes, 140/500/1000 split, undirected, no self-loops.
- ⏳ **Edge count for injection.** The two numbers count different things. Our PyG loader stores 10,556 directed entries, which is **5278** unique undirected edges. The README and published papers report **5429** edges. Why the counts differ hasn't been confirmed (one guess is duplicate links in the raw files). We need to pick one as the "original edge count" that injection rates are based on, and say which in the report.
- ✅ Added [notation.md](notation.md): every symbol in the method, defined.

---

## Open decisions

| Decision | Status | Notes |
|---|---|---|
| Autoencoder design | 🔄 implemented as a VAE (Laurin, `models/vae.py`); issues #2–#5 not yet updated | Confirm the loss choice (MSE on binary features) |
| Edge count baseline (5278 vs 5429) | 🔄 code uses 5278 | Confirm, and state it in the report |
| What "importance correction" means (ablation) | ⏳ (#6) | Not defined in the README; not implemented |
| Autoencoder vs. VAE | 🔄 code uses VAE | README calls VAE an extension; update the README or note it in the report |
| Cosine vs. distance similarity | 🔄 code uses distance (RBF) | Differs from the README formula for $s(v,u)$ |
| Data split (public 140/500/1000 vs 60/20/20) | 🔄 code uses 60/20/20 | Differs from the README |
| Fair baseline | ⏳ critical (#3) | ε = 1 control shows the architecture difference drives the gain |
| Tune τ, ε on validation | ⏳ (#3) | Currently fixed at 0.5 / 0.1 |
| Housekeeping (plots, deps, metadata) | ⏳ (#7) | |
