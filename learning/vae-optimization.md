# Optimizing the VAE: A Playbook

What to measure, why each lever works, how to tune it, and what to watch out for when improving our VAE. Read [vae-explained.md](vae-explained.md) first for the model and objective. Symbols are in [notation.md](notation.md). Which changes to make, and in what order, is ours to decide. Measurements come from the 2026-12-08 diagnostics ([separation-experiments.md](separation-experiments.md)).

---

## 0. Define "better" first

| Level | Metric | Bar to beat |
|---|---|---|
| 1. Did the VAE learn anything? | Reconstruction vs. **predict-the-average** (MSE per node) | Cora 17.22, WikiCS 1.84, PubMed 0.153. Our VAE is currently *worse* on all three |
| 2. Is $\mu$ useful for edges? | **Per-node AUC**, real vs. injected | Raw-feature cosine: 0.82 / 0.89 / 0.89 |
| 3. Does the GCN gain? | Paired $\Delta$ vs. the matching control | More than run-to-run noise (≈ 0.5 pp) |

Don't judge a VAE change by level 3 alone. GCN runs are slow and noisy; levels 1–2 take minutes.

---

## 1. Diagnose before changing anything

Log these for every VAE trained:

1. **Reconstruction on held-out nodes**, compared with the predict-the-average baseline.
2. **Total KL**, and **KL per latent dimension**.
3. **Active units**: the number of dimensions $d$ with $\operatorname{Var}_v[\mu_{v,d}] > 0.01$. This is how many of the 64 dimensions are actually used.
4. **Loss curve**: is it still falling at the last epoch?
5. **Per-node separation AUC** (cosine on $\mu$).

| Symptom | Likely cause | Lever |
|---|---|---|
| Loss still falling at the end | Undertrained | §4 |
| KL ≈ 0, no active units, reconstruction ≈ baseline | Posterior collapse | §3 |
| Reconstruction beats the baseline but AUC stays low | $\mu$ encodes the wrong things | §6–§8 |
| Good on training nodes, bad on held-out | Overfitting | §5 |

**Our logs** (Cora, β = 1): the loss is 23.7 → 19.9 → 18.5 → 17.9 at epochs 50 / 100 / 150 / 200, so it is **still falling**. Meanwhile the KL shrinks 1.55 → 0.42 → 0.11 → 0.04. So the model is both undertrained **and** collapsing.

---

## 2. Lever 1: the likelihood (the most important choice)

The reconstruction term $-\log p(x \mid z)$ encodes **what kind of data we think $x$ is**, and **how much reconstruction counts against KL**.

**Gaussian with fixed variance (current):**
$$-\log p = \frac{\lVert x - \hat x\rVert^2}{2\sigma_x^2} + \text{const}$$
- Summed MSE means $\sigma_x^2 = 1/2$.
- It's a poor fit for 0/1 data: the outputs aren't kept in $[0,1]$, and mostly-zero targets reward predicting ≈ 0 everywhere.

**Bernoulli (binary features, e.g. Cora):**
$$-\log p = -\sum_j \big[x_j \log \hat p_j + (1 - x_j)\log(1 - \hat p_j)\big], \qquad \hat p_j = \operatorname{sigmoid}(\text{decoder output}_j)$$
- In PyTorch: `F.binary_cross_entropy_with_logits(logits, x, reduction="sum")`. Pass the raw decoder outputs, with no sigmoid first; this is numerically stable.
- **Imbalance:** only 1.3% of Cora's entries are 1. The `pos_weight` argument upweights the ones. Using it is a design choice, because it changes what the model cares about.
- **Scale:** under Bernoulli, the reconstruction stakes on Cora are roughly ~100 nats per node (rough estimate), vs. 17 under our MSE. KL then matters relatively less, which counteracts collapse.

**Gaussian with learned variance (continuous features, e.g. WikiCS):**
$$-\log p = \tfrac12 \sum_j \Big[\frac{(x_j - \hat x_j)^2}{\sigma_j^2} + \log \sigma_j^2\Big]$$
- A learned $\sigma_j$ (per feature or shared) lets the model choose its own exchange rate ("σ-VAE"; Rybkin et al., 2021).
- With a fixed $\sigma$, we are secretly choosing β.

**Feature scale (PubMed):**
- Scaling $x$ by $k$ scales the MSE by $k^2$. That's the same as changing $\sigma_x$, and hence β.
- PubMed's total variance per node is only 0.15, so reconstruction barely counts there.
- Standardizing each feature (with training-node statistics) fixes the scale, but changes what "similar" means for cosine.

**Check:** if we standardize PubMed and keep MSE, what happens to the "most reconstruction can gain" number in [vae-explained.md](vae-explained.md) §5?

---

## 3. Lever 2: preventing posterior collapse

**Rate–distortion view** (Alemi et al., 2018, "Fixing a Broken ELBO"):
- **Rate** $R$ = KL: how many nats the code carries about $x$.
- **Distortion** $D$ = reconstruction loss.
- $D + \beta R$ picks one point on a trade-off curve. A large β drives $R \to 0$, which is collapse. Our runs sit at $R \approx 0.001$–$0.04$ nats.

| Tool | Mechanism | Settings to choose |
|---|---|---|
| **β < 1** | KL is cheaper, so the code keeps more information | β (the `beta` argument already exists) |
| **KL annealing** (Bowman et al., 2016) | β starts near 0 so the decoder learns to *use* z, then rises | Warm-up length, final β |
| **Cyclical annealing** (Fu et al., 2019) | Repeats the warm-up several times | Number of cycles, ramp fraction |
| **Free bits** (Kingma et al., 2016) | KL term $= \sum_d \max(\lambda, \overline{KL}_d)$: no penalty below λ nats per dimension | λ (e.g. 0.1–1); $\overline{KL}_d$ = batch average |
| **Learned decoder variance** | The model balances the trade-off itself | Shared or per-feature σ |

**Pitfalls:**
- **β < 1 changes what the objective means.** The ELBO is no longer a likelihood bound. That's fine for embeddings, but say so in the report.
- **Too little KL is also bad.** As β → 0 the encoder can shrink $\sigma \to 0$ and the model becomes a plain AE. In our β = 0 run on Cora, $\lVert\mu\rVert^2$ grew to 450–490, so the scale is uncontrolled. Cosine ignores scale, which is part of why it held up best at β = 0.

---

## 4. Lever 3: optimization

**Steps, not epochs.**
- Full-batch training on ~1,600 Cora nodes is **1 gradient step per epoch**.
- With mini-batches of size $B$, one epoch is $\lceil N/B \rceil$ steps: $B = 128$ gives ≈ 13 steps per epoch on Cora and ≈ 92 on PubMed.

**Settings and checks:**
- **Learning rate:** 1e-3 is a safe Adam default. Watch for oscillation if you raise it.
- **Stopping:** stop on **held-out reconstruction** (a slice of the training nodes) instead of after a fixed 200 epochs.
- **Convergence check:** the loss curve should be flat at the end. Ours isn't.
- **Numerics:** clamp `logvar` (e.g. to [−10, 10]) so `exp` can't overflow at small β. Gradient clipping is cheap insurance.

**Check:** at 200 epochs and lr 1e-3, how many parameter updates did the Cora VAE get, compared with mini-batches of 128 for 200 epochs?

---

## 5. Lever 4: capacity and regularization

| Setting | Now | Consider |
|---|---|---|
| Latent size | 64 | If few units are active, a smaller size (8–32) makes the space denser and cosine more meaningful |
| Encoder | 1 hidden layer, 256 units | Go wider or deeper only once the model is no longer undertrained or collapsed |
| Denoising | none | Randomly zero part of the input features (e.g. 10–30%) and reconstruct the clean $x$. This pushes $\mu$ toward *topic* over exact words |
| Weight decay / dropout | none | Use if held-out reconstruction is much worse than on training nodes |

**Rule:** add capacity only after fixing collapse and undertraining. A bigger model that ignores $z$ still ignores $z$.

---

## 6. Lever 5: training data and preprocessing

**Which nodes the VAE trains on.** Right now it uses training nodes only (60%).
- The VAE uses no labels, so training on all nodes' features is standard in transductive graph learning, and gives 67% more data.
- It's still a choice to state: "the VAE sees test nodes' features, never their labels."

**Preprocessing:**
- **Cora:** binary, which pairs with a Bernoulli likelihood. Row-normalizing (dividing by the word count) is common for GCNs but breaks the 0/1 assumption.
- **PubMed:** TF-IDF, nonnegative, tiny scale. Rescale or standardize.
- **WikiCS:** roughly centered already. Standardizing each feature is the usual step.

---

## 7. Lever 6: how the output is used

**Cosine on $\mu$** was the most stable score. RBF depends on the scale of $\mu$, which β changes a lot.

**Baselines** that show whether the VAE adds anything:
- **Cosine on raw $x$:** the benchmark.
- **Cosine on a PCA of $x$** with the same latent size. PCA is the optimal *linear* autoencoder; if the VAE can't beat it, the nonlinear and probabilistic parts aren't helping.

**τ must follow the score.** τ = 0.5 keeps the weights near uniform (see the selectivity table). Tuning chose 0.08–0.36. The right range depends on the score's spread, so re-tune τ whenever the score changes.

---

## 8. Lever 7: using the probabilistic model itself

These options are the most "VAE", and the easiest to motivate in a PGM course.

- **Decoder-likelihood score:** score edge $(u,v)$ by $\log p_\theta(x_v \mid z = \mu_u)$, i.e. how well $u$'s code explains $v$'s features.
  - It's directional; averaging both directions is one option.
  - It only makes sense once the decoder beats the average baseline.
- **Uncertainty:** discount uncertain neighbors using $\sigma_u$.
  - This only works when σ varies across nodes. At collapse σ ≈ 1 everywhere, which is why our variance score was at chance.
- **Divergence between posteriors:** compare the distributions $q(z \mid x_u)$ and $q(z \mid x_v)$, not just their means, e.g. with a symmetric KL or the Bhattacharyya distance between Gaussians.

---

## 9. Protocol: how not to fool ourselves

1. **Change one thing at a time**, and compare with the previous best on the same seeds.
2. **Keep separate injections for selection and evaluation.** Choosing VAE settings by AUC on the same injected edges used in the final GCN evaluation leaks into the test. Pick settings on a separate injection seed (e.g. seed 101), then evaluate on seeds 1–5.
3. **Use at least 3 seeds.** The AUC spread is about ±0.01, so differences under ~0.02 mean nothing.
4. **Report every variant tried,** not only the winner. The β sweep is itself a result.
5. **Write down why each change should help** before running it. That becomes the method section.

---

## 10. Suggested order

1. **Make it learn:** more steps, stopping on held-out reconstruction. Check that reconstruction beats the average baseline.
2. **Fit the likelihood to each dataset:** Bernoulli for Cora; standardize or rescale PubMed and WikiCS.
3. **Stop collapse:** annealing or free bits. Check that KL and active units go up.
4. **Measure separation:** cosine on $\mu$ vs. the raw-$x$ and PCA baselines.
5. **Only then:** latent size, denoising, the decoder-likelihood score, and GCN runs.

After each step, the separation diagnostic tells us within minutes whether it helped.

---

## Decisions

- ⏳ The likelihood for each dataset, and why.
- ⏳ Annealing or free bits, and how to choose its setting without touching test data.
- ⏳ Whether the VAE trains on all nodes' features, and how we justify it.
- ⏳ Which levers to try, in what order (ours to write; Claude extends the diagnostic to log active units, held-out reconstruction and a PCA baseline, and reviews and runs).
