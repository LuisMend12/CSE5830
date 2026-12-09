# Reading the Results: the ε = 1 Control and Where the Gain Comes From

> **Status: open questions, no answers.** This note explains what the ε = 1 control is and how the compared layers differ, records what the runs show, and lists the questions we need to answer for the slides and the report. What the results *mean* is ours to write; record it (and who decided) in [log.md](log.md). Symbols are defined in [notation.md](notation.md). Numbers come from the 2026-12-07 runs (see log.md and the slides).

## Concept: what a control is

A **control** changes only one thing relative to the method, so we can tell whether that one thing causes the effect.

Our weighted model differs from the standard GCN in **two** ways at once:

1. **The weights:** VAE-based $p(u \mid v)$ instead of degree-based normalization.
2. **The layer:** separate self/neighbor matrices, mean aggregation, no bias.

So "weighted beats standard" alone can't say which of the two causes the gain. The **ε = 1 control** keeps the weighted layer but switches the VAE weighting off:

$$p(u \mid v) = (1-\epsilon)\,\mathrm{softmax}_u\big(s(v,u)/\tau\big) + \frac{\epsilon}{|\mathcal N(v)|} \;\xrightarrow{\;\epsilon = 1\;}\; \frac{1}{|\mathcal N(v)|}$$

The VAE is still trained in the control run, but its softmax weights are multiplied by $1-\epsilon = 0$. As long as those weights are finite (no NaN or inf, since 0 × NaN = NaN), they never reach the GCN.

| Model | Layer | Weights | Compared with the next row, it isolates… |
|---|---|---|---|
| Standard GCN | `GCNConv` | degree-based | |
| Control (ε = 1) | weighted layer | uniform $1/\lvert\mathcal N(v)\rvert$ | the effect of the **layer** |
| Weighted (ε = 0.1) | weighted layer | VAE-based | the effect of the **weighting** |

**Example** (made up): node $v$ has 3 neighbors with VAE softmax values 0.6 / 0.3 / 0.1.
- With ε = 0.1, the weights are 0.573 / 0.303 / 0.123.
- With ε = 1, they are 0.333 / 0.333 / 0.333, whatever the VAE says.

**Class:** experimental design isn't a lecture topic; the mixture view of ε is in [concepts.md](concepts.md) §8–9.

## Concept: how the two layers differ

**Standard GCN** (PyG `GCNConv` with its defaults: self-loops added, symmetric normalization, bias), with $d_v$ the degree of $v$:

$$h_v' = W \sum_{u \in \mathcal N(v) \cup \{v\}} \frac{1}{\sqrt{(d_v+1)(d_u+1)}}\, h_u + b$$

**Weighted layer** (`WeightedGCNLayer`, [models/weighted_gcn.py](../models/weighted_gcn.py)); the control uses $p(u \mid v) = 1/|\mathcal N(v)|$:

$$h_v' = W_{\text{self}}\, h_v + W_{\text{nbr}} \sum_{u \in \mathcal N(v)} p(u \mid v)\, h_u$$

| | Standard GCN | Weighted layer / control |
|---|---|---|
| Node's own features | In the same sum as the neighbors, same $W$ (self-loop) | Separate term, own matrix $W_{\text{self}}$ |
| Weight on self | $1/(d_v+1)$ | No weight: the self term is added on its own, whatever the degree |
| Neighbor weights | $1/\sqrt{(d_v+1)(d_u+1)}$, which also depends on the neighbor's degree | $p(u \mid v)$; sums to 1 over the incoming edges of each node that has at least one (a node with no incoming edges gets no neighbor term) |
| Bias | yes | no |

Self-loops are removed from the graph in `prepare_graph` ([utils/graph_utils.py](../utils/graph_utils.py)). `GCNConv` adds its own self-loop back.

## Concept: why the two layers normalize differently (2026-12-08)

Luis asked why the standard GCN uses both degrees and why the uniform/weighted layer doesn't.

### Why `GCNConv` uses both degrees

In matrix form the layer multiplies by $\tilde D^{-1/2}\tilde A\,\tilde D^{-1/2}$, with $\tilde A = A + I$ (adjacency with self-loops) and $\tilde D$ its degree matrix. Splitting $\tilde D^{-1}$ into two halves, one on each side, gives $1/\sqrt{(d_v+1)(d_u+1)}$ for the message from $u$ to $v$. Reasons for this form (Kipf & Welling, 2017):

1. **Origin in spectral graph theory.** GCN simplifies filters based on the *normalized graph Laplacian* $I - D^{-1/2} A D^{-1/2}$, the symmetric form used in spectral graph theory. The symmetric normalization carries over.
2. **Stability when stacking layers.** With a self-loop on every node, no connected component is bipartite, so the eigenvalues of $\tilde D^{-1/2}\tilde A\,\tilde D^{-1/2}$ lie in $(-1, 1]$ (without self-loops the bound is $[-1, 1]$). Repeated multiplication by this operator therefore can't amplify features; with learned weight matrices in between, feature scale also depends on training. The `+1` from the self-loop is Kipf & Welling's "renormalization trick", added for this.
3. **The sender's degree matters too.** A neighbor connected to many nodes gets a smaller weight. Example (made up): $v$ has 2 neighbors, $a$ with degree 1 and $b$ with degree 99, so $d_v + 1 = 3$.
   - $a$: $1/\sqrt{3 \cdot 2} \approx 0.41$
   - $b$: $1/\sqrt{3 \cdot 100} \approx 0.058$
   - self: $1/3$

   A plain average would give each neighbor $1/3$. The intuition is that a hub's message is spread across many nodes, so it says less about any one of them.

### Why the weighted layer (and the ε = 1 control) uses only $v$'s neighbors

The method treats the weights as a **probability distribution over $v$'s neighbors**: that's how the README defines $p(u \mid v)$. A distribution must sum to 1 over $\mathcal N(v)$, and that forces normalization by the receiver only.
- The softmax part sums to 1 over $\mathcal N(v)$.
- The uniform part $1/|\mathcal N(v)|$ is the **uniform distribution** over $\mathcal N(v)$ and also sums to 1.
- So the mixture sums to 1, and at ε = 1 only the uniform distribution is left: a mean over neighbors.

The symmetric weights are not a distribution. In the example above they sum to about $0.41 + 0.058 + 0.33 \approx 0.80$, and the sum changes from node to node, because each weight also depends on the neighbor's degree $d_u$. They can't be read as "the probability that $v$ listens to $u$".

| | Symmetric (`GCNConv`) | Uniform / $p(u \mid v)$ (weighted layer) |
|---|---|---|
| Weight from $u$ to $v$ | $1/\sqrt{(d_v+1)(d_u+1)}$ | $1/\lvert\mathcal N(v)\rvert$, or the VAE-based $p(u \mid v)$ |
| Depends on | both degrees | only $v$'s neighbors |
| Sums to 1 over $v$'s neighbors? | no | yes (for nodes with incoming edges) |
| Origin | spectral derivation, stability across layers | the README's model: weights as a distribution over neighbors |

So the normalization difference follows from the method's design choice to make the weights probabilities. That's one reason the two layers differ in more than the VAE. The same kind of averaging is used elsewhere, e.g. GraphSAGE's mean aggregator with a separate self term.

**Class:** a softmax over neighbors as a Gibbs distribution, and the ε-mixture: [concepts.md](concepts.md) §8–9.

## What the runs show (observations)

- **ε = 0.1 vs the ε = 1 control** (same layer): close on Cora, WikiCS and PubMed. Paired by seed, the mean difference is at most 0.4 / 0.2 / 1.2 pp (WikiCS / PubMed / Cora) at any rate, with no consistent sign.
- **The ε = 1 control vs the standard GCN** (different layers): the control is more accurate on WikiCS and PubMed at every rate (WikiCS up to +17.9 pp). It's already ahead at 0% injection: +3.0 and +1.5 pp.
- **Run-to-run variation:** the standard GCN, same code and seeds, differed by up to 0.5 pp (WikiCS) and 0.25 pp (PubMed) per seed between two runs. On Cora it reproduced exactly. That is about as large as some of the ε differences above.
- **Weights vs similarity:** in seed 1 at 40%, injected edges have lower mean similarity but higher mean weight than real ones, on all three datasets. These are global means, not per node. **Correction (2026-12-08):** this comparison was likely confounded by degree. Normalized by degree, real edges get more weight than injected ones in every setting, but only slightly at τ = 0.5 ([separation-experiments.md](separation-experiments.md)).

**What these observations mean is open** (questions below). In particular, these are **hypotheses, not established results**:
- (H1) "the VAE weighting adds ~nothing";
- (H2) "the gain over the standard GCN comes from the layer". The layer differs in three ways at once, and only one τ/ε setting was run.

## Code trace: is the control a clean test? (2026-12-08)

Luis asked to confirm from the code that, with the VAE switched off, only the layer differs from the standard GCN. Claude traced it. The result is yes, with the caveats below.

**1. The VAE has exactly one path into the model.**
- Both models get the raw features `data.x` as input, not the VAE embeddings ([experiments/robustness_experiment.py](../experiments/robustness_experiment.py), `features=data.x` in both `train_and_evaluate` calls).
- The embeddings μ are used only in `WeightedGCN.forward`, which passes them to `calculate_neighbor_weights` ([models/weighted_gcn.py](../models/weighted_gcn.py), lines 169–174). `train_and_evaluate` only hands them to `model(...)`.
- In that function they become distances, then the RBF similarity, then the softmax `learned_weights`. These reach the result only through `(1 - epsilon) * learned_weights` (line 53).

**2. ε = 1 cuts that path** for finite `learned_weights` (there's no NaN guard in the code).
- `(1 - 1) * learned_weights = 0`, so `weights = uniform_weights = 1/degree` (lines 48–54).
- The control launcher passes `epsilon=1.0` to `run_experiments`, which passes it to `WeightedGCN(epsilon=…)` and then to `calculate_neighbor_weights`.

**3. Everything else is held equal.**
- Same split (seed 42).
- Same injected edges per seed: `inject_edges(..., seed=seed)` is called once per rate and shared by both models.
- `set_seed(seed)` runs before each model is built.
- Same hidden size, dropout, learning rate, weight decay and early stopping.

| Comparison | Only difference | Observed |
|---|---|---|
| ε = 0.1 vs ε = 1 | VAE weights vs uniform weights | close (≤ 0.4 / 0.2 / 1.2 pp, WikiCS / PubMed / Cora) |
| ε = 1 vs standard GCN | `WeightedGCNLayer` vs `GCNConv` | control more accurate on WikiCS / PubMed (up to +17.9 pp) |

**Limits**
1. **"The layer" is three changes bundled:** the separate self term, mean instead of symmetric normalization, and no bias. The comparison can't say which, if any, matters (Q3 below).
2. **Only τ = 0.5, ε = 0.1 was run.**
   - The RBF similarity lies in (0, 1], so $s/\tau \in (0, 2]$. The largest possible ratio between two neighbors' **softmax** weights (before mixing with ε) is $e^2 \approx 7.4$.
   - The **final** weights $(1-\epsilon)\,\mathrm{softmax} + \epsilon/|\mathcal N(v)|$ mix in a uniform part, so their ratio is at most that.
   - In the runs, mean similarities were around 0.5–0.66; individual similarities aren't bounded by that range.
   - The README's τ/ε tuning on validation would test other settings.
3. **Noise:** run-to-run variation (above) is about as large as some of the ε differences.

## Does this mean the VAE method doesn't work? (2026-12-08)

Luis asked whether the VAE method is "not working at all", with the advantage not coming from it. This is feedback on that reasoning: what the evidence can and can't support. The conclusion for the report is ours to write.

**Consistent with the runs, but not established:**
- (H1) In the configuration we ran (frozen μ, RBF, τ = 0.5, ε = 0.1), the VAE weighting adds little: replacing it with uniform weights changed accuracy by at most 0.4 / 0.2 / 1.2 pp, within or near run-to-run variation.
- (H2) The gain over the standard GCN is already present with the VAE switched off. Which layer difference (if any single one) drives it is untested.

**Not supported by the runs:**
- "A VAE can't help here" goes beyond the evidence: only one setting was tested, and at τ = 0.5 the weights can't move far from uniform. Two of the possible explanations:
  - **(a)** the VAE embeddings carry little signal about which edges are injected;
  - **(b)** a signal exists, but this weighting formula is too flat to use it.
- **Evidence relevant to (a) vs (b):**
  - The per-node rank / AUROC of the similarity in issue #5 measures whether injected edges score lower within each node, without involving the GCN. It's evidence for or against (a). It isn't decisive on its own (other explanations exist, e.g. the layer's sensitivity to the weights).
  - The global means hint at some signal (similarity 0.66 real vs 0.50 injected on WikiCS, seed 1, 40%).
- **The VAE's state:** the final KL is small on all three datasets. That is consistent with posterior collapse but doesn't prove it; the latent checks in issue #4 would add evidence.

How to frame this in the report, and whether to do #4 / #5 or test other τ values before Dec 16, is our decision.

## Open questions (ours to answer)

1. **Follow one node.** Node $v$ has 4 real neighbors, then injection adds 4 random ones. How much of $v$'s own features reaches $h_v'$ before and after?
   - In `GCNConv`, the self share is $1/(d_v+1)$.
   - In the weighted layer, $W_{\text{self}} h_v$ is added on its own.

   What happens to each as the number of random neighbors grows?
2. **Look at the 0% column.** On WikiCS and PubMed, the control beats the standard GCN with no injected edges. What does that say about whether the advantage is only about resisting fake edges? How does the gap change from 0% to 100%?
3. **Design the test.** For each candidate explanation (the separate self term, the mean vs symmetric normalization, the bias), which single-change model would confirm or rule it out? This is the same question as the fair comparison in issue #3.
4. **Is τ = 0.5 a fair test of the weighting?** Given limit 2 above, how different can the weights at ε = 0.1 actually be from uniform? Which τ (and ε) values would you try?
5. **Do H1 and H2 hold?** Given the noise and the single setting, what claim can we make, and what would we need to run to make a stronger one?
6. **Consequence for the method.** If H1 holds, what does that mean for the research question, and for what the VAE (or the variational extension, [variational-weights.md](variational-weights.md)) would need to do differently?
7. **Reading #5.** What would you conclude if the similarities *do* rank injected edges lower within each node, and what if they *don't*? Which parts of the pipeline (VAE training, what the VAE sees, τ, the layer) would each outcome point you to?
8. **Random injection and degrees.** Injection connects nodes regardless of degree. What does it do to $d_u$ for the fake neighbors and to $d_v$ for the receiver, and how does each normalization react?
9. **Which normalization should both models share (#3)?** Could we keep $p(u \mid v)$ as a distribution and still compare it fairly with `GCNConv`, and which baseline would that need? Or could we put the VAE weights *into* `GCNConv` (e.g. as edge weights), and what happens then to reading $p(u \mid v)$ as a probability?

## Decisions

- None yet. Write the hypothesis from Q1/Q2 and the test design from Q3 in [log.md](log.md) with the owner's name. Test models can be run on nitro on request.
