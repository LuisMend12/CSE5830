# Autoencoder: Implementation Plan

> **Status: split confirmed by Luis 2026-12-04; issues #2–#5 opened, unassigned.** This file splits the work into parts and defines how the parts hand data to each other. The design choices inside each part (latent size, loss, stopping rule, …) are **open** and are made by whoever owns that part. See [concepts.md](concepts.md) Part 1 for the background.

## Goal

Learn an embedding $z_v = f_\theta(x_v)$ for every paper $v$, then **freeze** it. The weighting step later compares embeddings with cosine similarity $s(v,u)$, so similar papers should get similar $z$'s.

## What each part hands to the next

```
data/Cora ──(1) load──▶ X  [2708 × 1433]
                          │
                          ▼
             (2) encoder f_θ / decoder ──▶ x̂
                          │
              (3) train, stop, freeze
                          │
                          ▼
              Z [2708 × d]  saved to results/autoencoder/
                          │
                          ▼
     (4) check Z ──▶ is it good enough for s(v,u)?  ──▶ weighting step
```

Proposed contract between the parts:

| Item | Proposed format | Why it matters |
|---|---|---|
| Features `X` | `float` tensor, shape `[2708, 1433]`, row $i$ = node $i$ | Every part reads the same matrix |
| Embeddings `Z` | `float` tensor, shape `[2708, d]`, same row order as `X` | The weighting step indexes `Z` by node id |
| Saved output | `results/autoencoder/` holding the model weights, `Z`, and the settings used | So the GCN runs reuse the same frozen embeddings and the run can be repeated |

---

## Part 1: Data loading (`src/data.py`)

**Does:** loads Cora through PyG and returns the features, the edges, the labels and the split masks. Every later script uses this one loader.

**Open decisions (owner):**
- Use the raw binary features, or preprocess them first (for example, row-normalizing)? This affects the loss choice in Part 2.
- Which edge count is the baseline for injection, 5278 or 5429? It isn't needed for the autoencoder, but this loader is the natural place to record it.

**Done when:** both scripts can import it, and it reproduces the numbers `scripts/download_data.py` checks.

## Part 2: Model (`src/autoencoder.py`)

**Does:** defines the encoder $f_\theta$ (from $x_v$ to $z_v$) and the decoder (from $z_v$ to $\hat{x}_v$), plus the reconstruction loss.

**Open decisions (owner):**
- Size $d$ of $z_v$, the number of layers and their widths, and the activations.
- The reconstruction loss, which has to suit sparse binary $x_v$ (concepts.md §3), and the decoder output activation that goes with it (§4).
- Plain autoencoder or VAE (§6, README extension).

**Done when:** a forward pass on `X` returns $\hat{x}$ with the same shape as `X`, and the loss is a finite number.

## Part 3: Training and freezing (`scripts/train_autoencoder.py`)

**Does:** trains the model, decides when to stop, and saves the frozen model and `Z`.

**Open decisions (owner):**
- Which nodes it trains on: all 2708, or only some? Does using val/test *features* (never labels) break any rule?
- Optimizer, learning rate, number of epochs, and the stopping rule.
- How to handle seeds so runs can be repeated.

**Done when:** one command trains the model and writes `results/autoencoder/` in the agreed format, and running it twice with the same seed gives the same `Z`.

## Part 4: Checking the embeddings (`scripts/check_embeddings.py`)

**Does:** checks whether `Z` is good enough to drive the neighbor weights before we build on it.

**Open decisions (owner):**
- What evidence would show that $s(v,u)$ is useful for spotting fake edges, and how to measure it.
- What counts as good enough to move on.

**Done when:** it prints or plots that evidence for a saved `Z`, and the result is recorded in [log.md](log.md).

---

## Order and dependencies

```
Part 1 ──▶ Part 2 ──▶ Part 3 ──▶ Part 4
```

Part 2 can start alongside Part 1 by using a random `X` of the right shape. Part 4 can be built against a random `Z` before Part 3 is finished.

## Who does what

| Part | Owner | Issue |
|---|---|---|
| 1. Data loading | unassigned | #2 |
| 2. Model | unassigned | #3 |
| 3. Training and freezing | unassigned | #4 |
| 4. Checking embeddings | unassigned | #5 |
