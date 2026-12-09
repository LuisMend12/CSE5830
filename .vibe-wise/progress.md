# Learning Progress

## Pending decision
Request (2026-12-09): "try all the strategies" with a pasted staged plan (Stage 1 controls incl. Adamic-Adar GCN; Stage 2 encoder GCN/MLP/DropEdge; Stage 3 cross-fitting; Stage 4 noise-aware mixture; Stage 5 reweighting). AI declined to implement strategies 1-5 (graded method code), gave feedback on the plan (Bayes example mixes per-pair prob with Bernoulli prob; MLP encoder makes encoder-side cross-fitting moot; control definition after 1a586b1; scope vs Dec 16), offered Stage 1 controls harness + run, review/run of learner's VGAE code.
Decision (2026-12-09, learner): use graph structure (VGAE direction). Asked how to train on a noisy graph; AI gave options (capacity + held-out early stopping, out-of-fold scoring, noise-aware mixture likelihood with posterior edge trust, iterative reweighting / small-loss, encoder graph choice, DropEdge) and an experiment skeleton with decisions left to the learner. Selection must not use injected-edge labels.
Request (2026-12-09, learner): train the VAE on graph structure, else switch to a VGAE. AI declined to write the model (graded method code); gave concepts, PyG VGAE API, pitfalls (trains on the noisy graph incl. injected edges; memorization of observed edges; structural baselines such as Jaccard needed) and offered to measure structural-baseline separation and to review/run the learner's VGAE. Awaiting learner's design answers: which graph it trains on, x+structure or structure only, how observed edges are scored without memorization, edge score (decoder prob vs embedding similarity).
Decision (2026-12-08, learner, REVISED same day): the method must stay VAE-guided. Raw-x cosine is NOT adopted as the method; it is the separation bar the VAE should reach. Stage: learner chooses how to make the VAE embeddings/score separate edges (levers: likelihood, collapse fixes, training steps, VAE-based score). AI re-runs the separation diagnostic on each variant the learner writes.
Superseded: switch the edge similarity to cosine on raw features x (after separation diagnostic: per-node AUC 0.82/0.89/0.89 for cos(x) vs <=0.67/0.87/0.72 for any VAE mu score; VAE recon worse than predict-the-mean on all 3).
Stage: Build — learner/Laurin change the similarity input and function (models/weighted_gcn.py calculate_neighbor_weights; experiments/robustness_experiment.py where embeddings are passed). AI pointed to the places and raised open questions (VAE role in research question, control under 1a586b1 degree-weighted eps, tau range for cosine). Then AI reviews and runs paired GCN (step 7) on nitro.
Earlier decision, now on hold:
Decision: Symmetric GCNConv-style layer with VAE edge weights in every model (learner's proposal, 2026-12-08; learning/symmetric-vae-layer.md).
Stage: Build checkpoint — awaiting learner's e_{u,v} formula (which VAE quantity, symmetric?, what d_hat becomes) and a VAE-keeping control (e.g. idea of removing embedding information). AI gave concepts + PyG API + plumbing only; learner/Laurin write function, model, wiring. Then AI reviews code and runs on nitro.
Earlier, still unanswered:
- What should the VAE add (use of sigma^2, a likelihood for 0/1 or TF-IDF features, collapse detection)? Asked 2026-12-07.
- Variational extension (#8, design note merged via PR #9): binary vs continuous a_vu, and how it enters aggregation. Asked 2026-12-07.
- Protocol: README plan vs what was run (#2).
Evidence the learner has (2026-12-07 runs, Laurin's code, run by AI on nitro): on Cora, WikiCS, PubMed the eps=1 control (uniform weights, same layer) matches eps=0.1 within 0.4/0.2/1.2 pp; the gain over GCNConv comes with uniform weights. Injected edges get higher mean weight (seed 1, 40%) — CORRECTED 2026-12-08: that raw mean was confounded by degree; degree-normalized (p*deg) real > injected in every setting, but weakly at tau=0.5. VAE KL small on all three.

## Superseded: autoencoder design (2026-12-04)
The 4-part split (#2-#5) was approved but Laurin's code already implements a VAE pipeline; the issues now carry review findings rather than build tasks.

## Final presentation (2026-12-05 → 2026-12-08)
- Syllabus: final presentation Dec 7/9, 5% of grade; AI must not generate final output. AI-made skeleton now has [run] figures/tables for Cora, WikiCS, PubMed incl. eps=1 control; all takeaway/conclusion TODOs still for the team to write.
