# Reading the Results: the ε = 1 Control and the Layer Advantage

> **Status: open questions, no answers.** This note explains what the ε = 1 control is and how the compared layers differ, then lists the questions we need to answer for the slides and the report. The answers are ours to write; record them (and who decided) in [log.md](log.md). Symbols are defined in [notation.md](notation.md). Numbers come from the 2026-12-07 runs (see log.md and the slides).

## Concept: what a control is

A **control** changes only one thing relative to the method, so we can tell whether that one thing causes the effect.

Our weighted model differs from the standard GCN in **two** ways at once:

1. **The weights:** VAE-based $p(u \mid v)$ instead of degree-based normalization.
2. **The layer:** separate self/neighbor matrices, mean aggregation, no bias.

So "weighted beats standard" alone can't say which of the two causes the gain. The **ε = 1 control** keeps the weighted layer but switches the VAE weighting off:

$$p(u \mid v) = (1-\epsilon)\,\mathrm{softmax}_u\big(s(v,u)/\tau\big) + \frac{\epsilon}{|\mathcal N(v)|} \;\xrightarrow{\;\epsilon = 1\;}\; \frac{1}{|\mathcal N(v)|}$$

The VAE is still trained in the control run, but its similarities are multiplied by $1-\epsilon = 0$, so they never reach the GCN.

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

**Standard GCN** (PyG `GCNConv`), with $d_v$ the degree of $v$:

$$h_v' = W \sum_{u \in \mathcal N(v) \cup \{v\}} \frac{1}{\sqrt{(d_v+1)(d_u+1)}}\, h_u + b$$

**Weighted layer** (`WeightedGCNLayer`, [models/weighted_gcn.py](../models/weighted_gcn.py)); the control uses $p(u \mid v) = 1/|\mathcal N(v)|$:

$$h_v' = W_{\text{self}}\, h_v + W_{\text{nbr}} \sum_{u \in \mathcal N(v)} p(u \mid v)\, h_u$$

| | Standard GCN | Weighted layer / control |
|---|---|---|
| Node's own features | In the same sum as the neighbors, same $W$ (self-loop) | Separate term, own matrix $W_{\text{self}}$ |
| Weight on self | $1/(d_v+1)$ | No weight: the self term is added on its own, whatever the degree |
| Neighbor weights | $1/\sqrt{(d_v+1)(d_u+1)}$, which also depends on the neighbor's degree | $p(u \mid v)$; sums to 1 for each node |
| Bias | yes | no |

Self-loops are removed from the graph in `prepare_graph` ([utils/graph_utils.py](../utils/graph_utils.py)). `GCNConv` adds its own self-loop back.

## What the results establish (facts)

- On Cora, WikiCS and PubMed, ε = 0.1 and the ε = 1 control are close. Paired by seed, the difference is at most 0.4 / 0.2 / 1.2 pp at any rate, with no consistent sign. **So the advantage over the standard GCN is not from the VAE weighting.**
- It comes from something in the layer, but **which of the differences in the table above matters hasn't been tested.**
- On WikiCS and PubMed, the control is already ahead at 0% injection: +3.0 and +1.5 pp.

## Code trace: is the control a clean test? (2026-12-08)

Luis asked to confirm from the code that, with the VAE switched off, the layer is what's left. Claude traced it. The result is yes.

**1. The VAE has exactly one path into the model.**
- Both models get the raw features `data.x` as input, not the VAE embeddings ([experiments/robustness_experiment.py](../experiments/robustness_experiment.py), `features=data.x` in both `train_and_evaluate` calls).
- The embeddings μ are used only in `WeightedGCN.forward`, which passes them to `calculate_neighbor_weights` ([models/weighted_gcn.py](../models/weighted_gcn.py), lines 169–174). `train_and_evaluate` only hands them to `model(...)`.
- In that function they become distances, then the RBF similarity, then the softmax `learned_weights`. These reach the result only through `(1 - epsilon) * learned_weights` (line 53).

**2. ε = 1 cuts that path exactly.**
- `(1 - 1) * learned_weights = 0`, so `weights = uniform_weights = 1/degree` (lines 48–54).
- The control launcher passes `epsilon=1.0` to `run_experiments`, which passes it to `WeightedGCN(epsilon=…)` and then to `calculate_neighbor_weights`.

**3. Everything else is held equal.**
- Same split (seed 42).
- Same injected edges per seed: `inject_edges(..., seed=seed)` is called once per rate and shared by both models.
- `set_seed(seed)` runs before each model is built.
- Same hidden size, dropout, learning rate, weight decay and early stopping.

| Comparison | Only difference | Result | Shows |
|---|---|---|---|
| ε = 0.1 vs ε = 1 | VAE weights vs uniform weights | ≈ equal (≤ 0.4 / 0.2 / 1.2 pp, WikiCS / PubMed / Cora) | The VAE weighting adds ~nothing |
| ε = 1 vs standard GCN | `WeightedGCNLayer` vs `GCNConv` | control ahead (WikiCS up to +17.9 pp) | The advantage is in the layer |

**Limits of what the trace shows**
1. **"The layer" covers three changes:** the separate self term, mean instead of symmetric normalization, and no bias. The trace can't say which one matters (Q3 below).
2. **Only τ = 0.5 was tested.** The RBF similarity lies in (0, 1], so $s/\tau \in (0, 2]$. The largest possible ratio between two neighbors' softmax weights is $e^2 \approx 7.4$. In the runs, similarities mostly lie around 0.5–0.66, so actual ratios are much smaller. "The weighting adds nothing" is shown for this setting only, not for the weighting idea in general. The README's τ/ε tuning on validation would test other settings.
3. **Noise:** on WikiCS and PubMed, the standard GCN differed by up to 0.5 / 0.25 pp per seed between two runs with the same code and seeds. Smaller ε differences can't be told apart from that.

## Does this mean the VAE method doesn't work? (2026-12-08)

Luis asked whether the VAE method is "not working at all", with the advantage not coming from it. This is feedback on that reasoning, separating what the evidence supports from what it doesn't. The conclusion for the report is ours to write.

**Supported by the runs:**
- **The weighting adds almost nothing** in the configuration we ran (frozen μ, RBF, τ = 0.5, ε = 0.1). Replacing it with uniform weights changes accuracy by at most 0.4 / 0.2 / 1.2 pp (WikiCS / PubMed / Cora).
- **The advantage over the standard GCN doesn't come from the VAE.** It's already there with the VAE switched off, so it comes from the layer.
- **The weights don't single out fake edges:** injected edges get a higher mean weight than real ones (seed 1, 40%, all three datasets).

**Not supported yet:**
- **"The VAE idea doesn't work"** goes further than the evidence. Only one setting was tested. With RBF similarity in (0, 1] and τ = 0.5, the weights can't move far from uniform. So the runs can't tell apart two explanations:
  - **(a)** the VAE embeddings carry no useful signal about which edges are fake;
  - **(b)** the signal exists, but this weighting formula is too flat to use it.
- **Measuring the signal directly would separate (a) from (b),** without the GCN: do injected edges get lower similarity than a node's real edges? That's the per-node rank / AUROC in issue #5. The global means hint at some signal (similarity 0.66 real vs 0.50 injected on WikiCS), but the weights don't follow it.
- **The VAE may be weak itself:** the final KL is tiny on all three datasets, a possible sign of posterior collapse (issue #4). A collapsed VAE would explain (a) for *this* VAE, not for the approach.

**Scope of the claim:**
- *Defensible:* "This implementation of VAE-guided weighting didn't improve robustness; the observed gain came from the layer."
- *Not yet defensible:* "Using a VAE can't work."

A negative result with a clean control is a legitimate finding for the report: the experiment caught that the method's apparent gain came from elsewhere. How to frame it, and whether to do #5 or test other τ values before Dec 16, is our decision.

## Open questions (ours to answer)

1. **Follow one node.** Node $v$ has 4 real neighbors, then injection adds 4 random ones. How much of $v$'s own features reaches $h_v'$ before and after?
   - In `GCNConv`, the self share is $1/(d_v+1)$.
   - In the weighted layer, $W_{\text{self}} h_v$ is added on its own.

   What happens to each as the number of random neighbors grows?
2. **Look at the 0% column.** On WikiCS and PubMed, the control beats the standard GCN with no injected edges. What does that say about whether the advantage is only about resisting fake edges? How does the gap change from 0% to 100%?
3. **Design the test.** For each candidate explanation (the separate self term, the mean vs symmetric normalization, the bias), which single-change model would confirm or rule it out? This is the same question as the fair comparison in issue #3.
4. **Is τ = 0.5 a fair test of the weighting?** Given the bound in limit 2 above, how different can the weights at ε = 0.1 actually be from uniform? Which τ (and ε) values would you try?
5. **Consequence for the method.** If the VAE weighting adds almost nothing on top of the layer, what does that mean for the research question, and for what the VAE (or the variational extension, [variational-weights.md](variational-weights.md)) would need to do differently?
6. **If #5 shows the similarities *do* rank injected edges lower within each node,** which part of the pipeline would you suspect is losing that signal?
7. **If #5 shows they *don't*,** what would you change about how the VAE is trained or what it sees? It currently sees only node features, never the graph.

## Decisions

- None yet. Write the hypothesis from Q1/Q2 and the test design from Q3 in [log.md](log.md) with the owner's name. Test models can be run on nitro on request.
