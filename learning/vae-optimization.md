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
| **Free bits** (Kingma et al., 2016) | KL term $= \sum_d \max(\lambda, \overline{KL}_d)$: each dimension's contribution is held at a floor of λ, so below λ it adds no gradient (the constant λ still appears in the loss) | λ (e.g. 0.1–1); $\overline{KL}_d$ = batch average |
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

## Experiment: decoder-variance sweep (2026-12-09) [run]

Luis asked to try different decoder variances. The goal was the value that increases our advantage the most.

**Why β is the same knob as the variance.** With a Gaussian decoder of variance $\sigma_x^2$, the loss is
$$\frac{\text{MSE}}{2\sigma_x^2} + \text{KL} = \frac{1}{2\sigma_x^2}\big(\text{MSE} + 2\sigma_x^2\,\text{KL}\big).$$
The two objectives differ only by a positive constant factor, so they have the same minimizers as `train_vae(beta = 2σ_x²)`. With Adam, this doesn't guarantee identical training trajectories. Adam is only approximately invariant to scaling the loss (its ε term, weight decay and finite precision break exact invariance). The sweep needed no new model code.

**Setup**
- **Code:** the earlier version (before `1a586b1`: μ, RBF, uniform ε part).
- **Values tried:** σ_x² ∈ {0.5 (current), 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001}.
- **Runs:** 5 seeds × 7 injection rates. Per dataset, the weighted GCN used the hyperopt-tuned settings, including the tuned τ and ε.
- **Advantage:** weighted minus the ε = 1 control, paired by seed.
- **Selection:** σ_x² is chosen by **validation** advantage; test is reported but not used for the choice.
- **Raw files:** `results/sweep_var_2026-12-09/` (local).

**Advantage (pp), mean over 5 seeds × 7 rates.** Each cell is validation / test; for WikiCS, the test value at rates ≥ 40% is in brackets.

| σ_x² (β) | Cora | WikiCS | PubMed |
|---|---|---|---|
| **0.5 (1)**, current | **+0.09** / +0.31 | +0.31 / +0.54 (+0.72) | **+0.09** / +0.06 |
| 0.1 (0.2) | −0.47 / −0.48 | −0.21 / −0.24 | +0.09 / +0.10 |
| 0.02 (0.04) | −0.48 / −0.13 | +0.13 / +0.36 | +0.04 / −0.01 |
| 0.005 (0.01) | −0.38 / +0.64 | +0.31 / +0.51 | +0.02 / −0.04 |
| 0.002 (0.004) | −0.38 / +0.44 | +0.42 / **+0.69 (+1.00)**, 30/35 wins | +0.06 / −0.03 |
| 0.001 (0.002) | −0.51 / +0.37 | **+0.44** / +0.66 (+0.94) | +0.05 / −0.02 |

**What the VAE learned**, going from σ_x² = 0.5 to 0.001:

| | Cora | WikiCS | PubMed |
|---|---|---|---|
| Validation reconstruction of $\mu$ (predict-the-average baseline) | 17.52 → 16.81 (17.05) | 3.42 → **0.80** (1.84) | 0.298 → 0.151 (0.151) |
| Active units (of 64) | 0 → 63 | 0 → 64 | **0 → 0** |
| Per-node AUC, cosine on $\mu$ (raw-$x$ benchmark) | 0.60 → 0.67 (0.82) | 0.75 → 0.87 (0.89) | 0.71 → 0.71 (0.89) |

**Observations** (not conclusions):
- **Chosen by validation:** Cora 0.5, i.e. no change. WikiCS 0.001–0.002. PubMed 0.5, though every value is within ±0.1 pp.
- **WikiCS:** a smaller variance makes the VAE learn. Reconstruction falls below half the baseline, all units become active, and the AUC nearly reaches the benchmark. The chosen value adds about +0.1 to +0.15 pp of advantage on average, and about +0.2 to +0.3 pp at injection rates ≥ 40%. That is small next to the per-seed noise (≈ 0.5 pp), though it is a mean over 35 pairs.
- **Cora:** units become active, but reconstruction barely beats the baseline and the AUC moves only 0.60 → 0.67. The validation advantage is negative for every σ_x² < 0.5. The test gains at 0.005 can't be selected, because validation disagrees with them.
- **PubMed:** still fully collapsed at every variance. There are 0 active units and reconstruction equals the baseline. $\lVert\mu\rVert^2$ grows, but $\mu$ is the same vector for every node. So the variance alone isn't the bottleneck there.

**Caveats**
- τ and ε were tuned at σ_x² = 0.5. A more informative $\mu$ probably needs a different τ, so the smaller variances may be underrated.
- Only 200 full-batch gradient steps were used.

**Possible next steps** (ours to decide):
1. Retune τ and ε at σ_x² = 0.002 on WikiCS.
2. For Cora and PubMed: more gradient steps (§4) and a likelihood that fits the data (§2).

---

## Decisions

- ⏳ The likelihood for each dataset, and why.
- ⏳ Annealing or free bits, and how to choose its setting without touching test data.
- ⏳ Whether the VAE trains on all nodes' features, and how we justify it.
- ⏳ Which levers to try, in what order (ours to write; Claude extends the diagnostic to log active units, held-out reconstruction and a PCA baseline, and reviews and runs).
