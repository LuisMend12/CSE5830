# Learning Notes

Notes on the concepts and design decisions behind this project, written as we work through them. They are meant for both group members.

Each topic gets its own file. A file covers:

- **Concept**: what the idea is and how it works
- **Why it matters here**: how it affects this project
- **Decisions**: what has been decided so far (and by whom), and what is still open. These notes don't settle open design choices; the person who owns that part does.

## Topics

- [project-overview.md](project-overview.md): start here: the whole project on one page (pipeline, proposal vs implementation, results, what's known vs suspected, open decisions)
- [analysis-so-far.md](analysis-so-far.md): the current approach, what the evidence says (observed vs hypothesis), how the bottlenecks connect, ways to improve ranked by evidence, and open decisions (2026-12-09); effective-neighbor weights and an outside plan checked against the code added later that day
- [log.md](log.md): work log of what's been done, what was decided, and what's still open
- [autoencoder-plan.md](autoencoder-plan.md): the autoencoder split into 4 parts and their hand-offs (issues #2–#5)
- [variational-weights.md](variational-weights.md): proposed extension that treats edge trust as a latent variable with a VAE-style posterior (concepts + open design questions)
- [control-analysis.md](control-analysis.md): what the ε = 1 control is, how the standard GCN and weighted layers differ, and the open questions on where the advantage comes from
- [symmetric-vae-layer.md](symmetric-vae-layer.md): proposed design: a symmetric `GCNConv`-style layer with VAE edge weights in every model (concepts, PyG API, open decisions, where the code connects)
- [separation-experiments.md](separation-experiments.md): plan for checking whether VAE similarities separate real from injected edges (ROC-AUC, β, RBF vs cosine, variance, τ), with feedback and the running diagnostic
- [vae-explained.md](vae-explained.md): the VAE through our code (model, encoder, ELBO, what MSE assumes), what it actually learned (worse than predicting the average), and every lever for improving it
- [vae-optimization.md](vae-optimization.md): playbook for improving the VAE: scoreboard, diagnostics, every lever (likelihood, collapse, optimization, capacity, data, use of μ, probabilistic scores), protocol and suggested order
- [vgae.md](vgae.md): bringing graph structure in (structure-input VAE vs VGAE), PyG VGAE API, traps (noisy training graph, memorization), and structural baselines (common neighbors, Jaccard, Adamic–Adar) a structure-aware model must beat
- [ablation.md](ablation.md): τ and ε ablation at 40% injection (setup, results per dataset, observations); all three datasets; where the advantage comes from (layer vs weighting, and what a VGAE could add)
- [clean-comparison.md](clean-comparison.md): every model tuned the same way on a separate selection seed: standard GCN, uniform control, VAE (two σ_x²), Adamic–Adar and raw-feature cosine baselines in the same layer
- [concepts.md](concepts.md): what we need to know from the class for each part of the project, with lecture pages and MIT readings
- [notation.md](notation.md): definitions of every symbol used in the project
- [resources.md](resources.md): reading for each part of the project (MIT OCW first, then CSE 5830 course files)
