# Clean Comparison: Every Model Tuned the Same Way (2026-12-09)

**Why this run.** It fixes two weak points of the earlier hyperparameter tuning ([project-overview.md](project-overview.md) §6), and it adds the Stage 1 baselines from the VGAE plan ([vgae.md](vgae.md)):

1. **Separate seeds.** Earlier, seed 1 was used both to choose settings and to evaluate. Now settings are chosen on **seed 101**, and results come from **seeds 1–5**.
2. **Equal tuning.** Earlier, the uniform control reused the weighted model's tuned settings. Now **every model gets its own tuning** with the same budget.

Run by Claude on nitro (Luis asked for more results). It uses the code from before `1a586b1`: $\mu$, RBF, and a uniform ε part. The script is `baselines.py`; results will be in `results/baselines_2026-12-09/` (local).

---

## Models

All six models use the same seeds, the same split (60/20/20, seed 42) and the same injected edges.

| Model | Layer | Edge score $s(v,u)$ | Tuned |
|---|---|---|---|
| Standard GCN | `GCNConv` | — | training settings |
| Uniform control | weighted layer, ε = 1 | — (weights $1/\lvert N(v)\rvert$) | training settings, **on its own** |
| VAE, $\sigma_x^2 = 0.5$ (current) | weighted layer | RBF on $\mu$, β = 1 | τ, ε + training settings |
| VAE, $\sigma_x^2 = 0.002$ | weighted layer | RBF on $\mu$, β = 0.004 | τ, ε + training settings |
| **Adamic–Adar** (baseline) | weighted layer, same softmax/ε weighting | Adamic–Adar on the observed graph | τ, ε + training settings |
| **Raw-feature cosine** (baseline) | weighted layer, same softmax/ε weighting | cosine of raw $x$ | τ, ε + training settings |

- **Training settings searched:** learning rate, weight decay, dropout, hidden size.
- **Weighting settings searched:** τ (loguniform 0.01–10) and ε (uniform 0–1).
- The Adamic–Adar and cosine models are **baselines**, not our method. The harness feeds their scores into our existing layer and weighting.

## Protocol

- **Selection:** hyperopt TPE, 100 trials per model, maximizing **validation** accuracy. The selection graph uses injection seed 101 at 40%; the VAE and model are also seeded with 101.
- **Evaluation:** seeds 1–5 × rates 0, 10, 20, 40, 60, 80, 100%. We record test and validation accuracy.
- **Comparisons**, paired by seed with the number of seed wins:
  - each VAE model vs the uniform control: does the VAE weighting help?
  - $\sigma_x^2 = 0.002$ vs 0.5: does the better WikiCS VAE help once τ is retuned?
  - VAE vs Adamic–Adar and vs raw-feature cosine: does the VAE beat the simple baselines **in the GCN**, not only in AUC?
- The injected/real labels are not used for selection.

## Results

Pending: the run is in progress on nitro. They will be added here.

## ogbn-arxiv (running, 2026-12-09)

Luis asked to add ogbn-arxiv and chose the **official OGB split** and **30 trials** per model.

- **Data:** 169,343 nodes, 2,315,598 directed edge entries after making the citation graph undirected, 128 features (averaged word embeddings), 40 classes.
- **Split:** OGB time split: train ≤ 2017 (90,941 nodes), validation 2018 (29,799), test 2019 (48,603). This differs from the random 60/20/20 split used on the other three datasets.
- **Models, seeds, rates:** the same six models, selection seed 101 at 40%, evaluation seeds 1–5 × 7 rates.
- **Trials:** 30 per model instead of 100, because of cost (about 20 s per trial).
- **Injection:** the repo's `inject_edges` builds a dense N × N matrix (~29 GB here). The harness uses `arxiv_data.inject_sparse` instead. It samples from the **same distribution** (uniform over unordered non-edge, non-self pairs, without replacement, added in both directions), but with a different random stream. Checked at 100%: 2,315,598 injected entries, no duplicates.
- **Adamic–Adar** is computed in edge chunks; the values are the same as the unchunked version.
- Needs the `ogb` package (installed in the project venv on nitro).
- These differences have to be stated wherever the arxiv numbers appear.

Results will be added here.

## Decisions

- ⏳ How to read the results for the report (ours).
- ⏳ Whether the Adamic–Adar and cosine baselines go into the final comparison and slides (ours).
- ✅ ogbn-arxiv: official split, 30 trials (Luis, 2026-12-09).
