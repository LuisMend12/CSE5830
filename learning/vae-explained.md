# The VAE, Explained Through Our Code

How our VAE ([models/vae.py](../models/vae.py)) works, what it actually learned on our data, and every lever for improving it. Symbols are in [notation.md](notation.md). Measurements come from the separation diagnostic of 2026-12-08 ([separation-experiments.md](separation-experiments.md)).

---

## 1. The model: what a VAE assumes

A VAE is a **probabilistic generative model** with one latent variable per node:

$$z_v \sim p(z) = \mathcal N(0, I) \qquad\qquad x_v \sim p_\theta(x \mid z_v)$$

- $z_v$ is hidden. It is meant to be a compact explanation of node $v$'s features $x_v$.
- The **decoder** (`self.decoder`: 64 → 256, ReLU, 256 → input size) outputs the parameters of $p_\theta(x \mid z)$.
- To use the model we want the **posterior** $p(z \mid x)$: given a node's features, what is its latent code? It can't be computed exactly, so it is approximated.

## 2. The encoder: approximate inference

The **encoder** approximates the posterior with a Gaussian:

$$q_\phi(z \mid x) = \mathcal N\big(\mu_\phi(x),\ \operatorname{diag}(\sigma^2_\phi(x))\big)$$

In the code:

| Code | Shape | Gives |
|---|---|---|
| `self.encoder` | input size → 256, ReLU | hidden features |
| `fc_mu` | 256 → 64 | $\mu$ |
| `fc_logvar` | 256 → 64 | $\log\sigma^2$ (the log keeps the variance positive) |

This is **amortized inference**: one network gives the approximate posterior for every node, instead of optimizing $q$ separately per node. The price is the **amortization gap**: a small encoder may not find the best $q$ for each node.

## 3. The objective: the ELBO

For any $q$:

$$\log p_\theta(x) = \underbrace{\mathbb E_{q}\big[\log p_\theta(x \mid z)\big] - D_{KL}\big(q(z\mid x)\,\|\,p(z)\big)}_{\text{ELBO}} + \underbrace{D_{KL}\big(q(z \mid x)\,\|\,p(z \mid x)\big)}_{\ge 0}$$

Maximizing the ELBO raises the likelihood and pulls $q$ toward the true posterior at the same time. `vae_loss` is the negative ELBO:

| Term | Code | Role |
|---|---|---|
| Reconstruction $-\mathbb E_q[\log p(x\mid z)]$ | `F.mse_loss(..., reduction="sum") / N` | rewards $z$ for carrying information about $x$ |
| KL to the prior | `-0.5 * sum(1 + logvar - mu² - exp(logvar))` | penalizes $q$ for moving away from $\mathcal N(0, I)$ |
| β | `beta * kl_divergence` | how much the KL counts (β = 1 is the true ELBO) |

KL per dimension: $\tfrac12(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$. This is 0 only when $\mu = 0$ and $\sigma = 1$. So **every bit of information a dimension carries about $x$ costs KL.** That's the central tension of a VAE.

**Reparameterization trick** (`reparameterize`): $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal N(0, I)$. Because the randomness is in $\epsilon$, gradients flow through $\mu$ and $\sigma$.

## 4. The hidden choice inside MSE

MSE means assuming a Gaussian likelihood $p(x \mid z) = \mathcal N(\hat x, \sigma_x^2 I)$:

$$-\log p(x \mid z) = \frac{\lVert x - \hat x\rVert^2}{2\sigma_x^2} + \text{const}$$

Summed MSE with weight 1 means **$\sigma_x^2 = 1/2$, chosen implicitly.** That number sets the exchange rate between reconstruction and KL. A smaller $\sigma_x^2$ acts like a smaller β, so **the likelihood and its scale are a lever as important as β.**

## 5. What our VAE actually learned [run]

The **predict-the-average baseline** is a decoder that ignores $z$ and always outputs the mean training feature vector. **Both rows below are on the training nodes.**
- The baseline is computed on the training nodes. There, its MSE per node equals the total feature variance of those nodes.
- The VAE value is the reconstruction from its own training log (β = 1, seed 1, epoch 200), on sampled $z$.

On held-out nodes the baseline is different. The decoder-variance sweep in [vae-optimization.md](vae-optimization.md) uses validation nodes, which is why its Cora baseline is 17.05.

| | Cora | WikiCS | PubMed |
|---|---|---|---|
| Predict-the-average MSE (training nodes) | 17.22 | 1.84 | 0.153 |
| **VAE reconstruction** (training nodes, sampled $z$) | **17.82** | **2.01** | **0.346** |
| Final KL (nats) | 0.035 | 0.006 | 0.001 |
| Features | binary, 1.3% nonzero | continuous, −2.0 to 2.5 | TF-IDF, 10% nonzero, max 1.26 |

**On all three datasets the VAE reconstructs worse than a constant.** With KL ≈ 0 as well, this is **consistent with posterior collapse, but does not establish it**: the run is also undertrained (only 200 steps, see below), and the reconstruction is measured on sampled $z$. What it does show is that this training run did not learn a useful reconstruction.

**Why the objective drives it there.**
- The most reconstruction can gain by using $z$ is the baseline itself, because the loss can't go below 0. That's about 17 on Cora, 1.8 on WikiCS and 0.15 on PubMed.
- Any information in $z$ costs KL. On PubMed the whole possible reward is 0.15, so ignoring $z$ is the cheapest solution.
- This is consistent with the β sweep: lowering β helped separation most on WikiCS.

**Why it's *worse* than a constant, not equal:**
- Training is full batch, so 200 epochs are only **200 gradient steps** at lr 1e-3.
- The reconstruction is measured on sampled $z$. When $q \approx \mathcal N(0, I)$, the decoder gets pure noise and has to learn to ignore it.

## 6. Training and use in our code, step by step

1. `train_vae(features=data.x[train_mask])` trains on the **training nodes' features only**.
2. Each epoch is one full-batch pass that samples $z$. There's no validation set and no early stopping; it runs a fixed 200 epochs.
3. Afterwards, `encode(data.x)` gives $\mu$ (and $\log\sigma^2$) for **all** nodes. The reported runs used $\mu$; since commit `1a586b1` the experiment uses one sample $z$.
4. Adding the variance to the distance (step 5 of the separation plan) hurt at β = 1. That's expected: in a collapsed VAE, $\sigma \approx 1$ everywhere, so the variance carries no information about the node.

## 7. Why even a working VAE isn't guaranteed to help

- The VAE is trained to **reconstruct features**, not to **tell real neighbors from fake ones**.
- $\mu$ is a compressed version of $x$, so it can't contain more information about $x$ than $x$ itself. To beat raw $x$, it has to throw away the *right* noise, for example by mapping papers on the same topic but with different words to nearby codes.
- Geometry: the prior is isotropic, so Euclidean distance in $z$ depends on how much each dimension is used. Cosine ignores the vector length, which is part of why cosine on $\mu$ was more stable across β.

## 8. Levers, by the problem they target

**A. Collapse (z ignored).** Check by watching reconstruction vs. the baseline, the KL, and the number of active units.
- **β < 1:** weaker pull to the prior (β-VAE; Higgins et al., 2017).
- **KL annealing:** β starts near 0 and grows during training (Bowman et al., 2016).
- **Free bits:** each dimension's KL contribution is held at a floor of λ nats, so below λ the KL adds no gradient for that dimension (Kingma et al., 2016).
- **Learned decoder variance:** let the model choose its own exchange rate (Rybkin et al., 2021, "σ-VAE").
- **Active units:** count the dimensions whose $\mu$ varies across nodes (variance > 0.01).

**B. Likelihood mismatch.**
- **Cora (binary, sparse):** a Bernoulli decoder (sigmoid output with binary cross-entropy). By a rough estimate, this raises the reconstruction stakes to about 100 nats per node, compared with 17 under MSE.
- **PubMed:** the feature scale is tiny (total variance 0.15). Rescale it, or pick a likelihood for nonnegative sparse values.
- **WikiCS:** already roughly centered. Standardizing each feature is the usual step.

**C. Optimization.**
- More gradient steps: mini-batches, more epochs, a tuned learning rate.
- Stop on held-out reconstruction instead of after a fixed 200 epochs.
- Minimum bar: reconstruction must beat the predict-the-average baseline.

**D. Capacity and regularization.** A deeper or wider encoder; a smaller latent size if most units are inactive; denoising (randomly drop input features during training); weight decay or dropout.

**E. Training data.** Train on all nodes' features instead of training nodes only. No labels are involved, but whether this is acceptable is a choice to state explicitly.

**F. Aligning with the task** (bigger design changes).
- An extra loss using the observed edges (contrastive or link prediction). Careful: the observed graph contains the injected edges.
- Using the uncertainty, which only makes sense once $\sigma$ is no longer ≈ 1.

**G. Downstream use.** Cosine vs. RBF. τ: at τ = 0.5 the weights stay nearly uniform.

## 9. How to know an improvement is real (cheap to expensive)

1. Reconstruction beats the average baseline, and the KL and number of active units go up.
2. The per-node separation AUC goes up. The bar is raw-feature cosine: 0.82 / 0.89 / 0.89 on Cora / WikiCS / PubMed.
3. The paired GCN gain $\Delta$ over the matching control is larger than run-to-run noise, with settings chosen on validation.

**Question for us:** raw-feature cosine already reaches 0.82–0.89. If the VAE only gets close to that, what does it add? The answer decides what we claim in the report.
