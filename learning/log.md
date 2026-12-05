# Work Log

What has been done on the project, newest first. Each entry records what was done, what was decided, and what is still open. Notes on concepts live in [concepts.md](concepts.md).

**Status key:** ✅ done · 🔄 in progress · ⏳ open decision

---

## 2026-12-04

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
- ⏳ **Edge count for injection.** PyG has **5278** unique undirected edges, but the README says **5429**. The likely reason is that the raw files contain duplicate links; this hasn't been verified. We need to pick one as the "original edge count" that injection rates are based on, and say which in the report.
- ✅ Added [notation.md](notation.md): every symbol in the method, defined.

---

## Open decisions

| Decision | Status | Notes |
|---|---|---|
| Autoencoder design | 🔄 split into issues #2–#5 | Each issue lists its own open decisions |
| Edge count baseline (5278 vs 5429) | ⏳ | Affects how many fake edges each rate adds |
| What "importance correction" means (ablation) | ⏳ | Not defined in the README |
| Autoencoder vs. VAE | ⏳ | VAE listed as an extension |
