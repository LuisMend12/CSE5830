# Work Log

What has been done on the project, newest first. Each entry records what was done, what was decided, and what is still open. Notes on concepts live in [concepts.md](concepts.md).

**Status key:** ✅ done · 🔄 in progress · ⏳ open decision

---

## 2026-12-07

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
| What "importance correction" means (ablation) | ⏳ | Not defined in the README; not implemented |
| Autoencoder vs. VAE | 🔄 code uses VAE | README calls VAE an extension; update the README or note it in the report |
| Cosine vs. distance similarity | 🔄 code uses distance (RBF) | Differs from the README formula for $s(v,u)$ |
| Data split (public 140/500/1000 vs 60/20/20) | 🔄 code uses 60/20/20 | Differs from the README |
| Fair baseline | ⏳ | Architecture differs between the two models (review note 1) |
