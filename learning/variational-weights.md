# Extension: Variational (VAE-Style) Edge Weights

> **Status: proposal, design open.** This note collects the concepts and the **open design questions** for extending the neighbor weighting into a variational model. It doesn't choose answers; whoever owns the issue makes those decisions and records them in [log.md](log.md). Symbols are defined in [notation.md](notation.md).

## Why consider this

Our current weights $p(u \mid v)$ are a **fixed function** of the frozen embeddings $z_v$. The results show they don't separate injected edges from real ones: injected edges get a slightly *higher* mean weight, and the $\epsilon = 1$ control (uniform weights, same layer) is similar to the weighted model, with no consistent gap (see the ε=1 entry in [log.md](log.md)). A variational version would instead treat **whether an edge is real** (or how much to trust it) as a **hidden random variable**. Its posterior would then be inferred from data, the same way a VAE infers $z$ from $x$.

---

## Concepts we need

### 1. Edges as latent variables
**Concept.** Introduce a hidden variable $a_{vu}$ for each observed edge $(v,u)$. For example, $a_{vu} \in \{0,1\}$ could mean "this edge is real", or $a_{vu} \in [0,1]$ could be a trust level. The observed graph is then a noisy view of a hidden clean graph.
**Why it matters here.** This states our problem (injected edges) directly as a PGM: observed edges, a hidden "real or injected" variable, and an inference problem. The syllabus asks for exactly that.
**Caveat (identifiability).** Latent edge variables alone don't guarantee we can recover which edges are injected. Without labels, or assumptions that make real and injected edges look different in the observed data, "real" vs "injected" may not be identifiable. Which assumptions we rely on is an open question (see Q2 below).
**Class:** Lec 15 (latent variable models, pp. 31–34); Lec 22 (missing data & structure learning). **MIT:** 6.438 lecture notes (learning graphical models).

### 2. Variational inference and the ELBO
**Concept.** When the true posterior $p(a \mid \text{data})$ is intractable, choose a simpler distribution $q(a)$ and maximize the evidence lower bound (ELBO):
$\log p(\text{data}) \ge \mathbb{E}_{q}[\log p(\text{data} \mid a)] - \mathrm{KL}(q(a)\,\|\,p(a))$.
The first term rewards explaining the data. The second keeps $q$ close to the prior.
**Why it matters here.** This would replace our fixed weight formula with a *learned* posterior over edge trust, trained by one objective.
**Class:** Lec 11 (inference as optimization, mean field); Lec 17 pp. 30–34 (ELBO in VAE form). **MIT:** 6.7960 Lec 15.

### 3. Amortized inference (the "VAE" part)
**Concept.** Instead of optimizing a separate $q(a_{vu})$ for every edge, a single **inference network** $q_\phi(a_{vu} \mid \cdot)$ with parameters $\phi$ maps each edge's inputs to its posterior. A VAE's encoder does the same for $z$.
**Why it matters here.** The intent is that one network can *score* any edge given its inputs, including edges added after training. Being able to score an edge doesn't guarantee the score tells real from injected; that has to be measured (Q7).
**Class:** Lec 17 pp. 29–34. **MIT:** 6.7960 Lec 15.

### 4. Gradient estimators for continuous and discrete latents
**Concept.** Backpropagation needs gradients through samples. Continuous Gaussian samples use $z = \mu + \sigma \odot \varepsilon$. Discrete or binary variables need either a continuous *relaxation* that can be reparameterized (e.g. Gumbel-softmax / Concrete) or a score-function (REINFORCE) estimator, which is not a reparameterization trick.
**Why it matters here.** If $a_{vu}$ is binary, this decides how the model is trained.
**Class:** Lec 17 (reparameterization trick). **MIT:** 6.7960 Lec 15.

### 5. Priors and the mixture we already have
**Concept.** The prior $p(a)$ encodes what we believe before seeing the data, e.g. "most observed edges are real."
**Why it matters here.** Keep two meanings apart. The current $p(u \mid v)$ (softmax mixed with uniform, [concepts.md](concepts.md) §8–9) is a distribution over a node's neighbors used for aggregation; it is *not* a probability that an edge is real. A prior over edge validity is a separate object, and whether (and how) to build it from $s(v,u)$ or a fixed "fraction real" is open (Q2).
**Class:** Lec 15 (prior, likelihood, posterior); Lec 16 pp. 4–6 (mixtures).

### 6. Related work to read (verify each before citing)

Lecture page references in this note were mapped from the course files and should be re-checked before citing them in the report.

- Kipf, T. N. & Welling, M. (2016), *Variational Graph Auto-Encoders*. arXiv:1611.07308 (NIPS Bayesian Deep Learning Workshop). A variational model of graph structure.
- Kipf, T., Fetaya, E., Wang, K.-C., Welling, M. & Zemel, R. (2018), *Neural Relational Inference for Interacting Systems*. ICML 2018. Infers latent relations between interacting objects; related to our edge-trust problem by analogy only.
- Franceschi, L., Niepert, M., Pontil, M. & He, X. (2019), *Learning Discrete Structures for Graph Neural Networks*. ICML 2019. Learns a distribution over edges jointly with the GNN.
- Zhang, Y., Pal, S., Coates, M. & Üstebay, D. (2019), *Bayesian Graph Convolutional Neural Networks for Semi-Supervised Classification*. AAAI 2019. Treats the observed graph as a sample from an assortative mixed-membership stochastic block model.
- Luo, D. et al. (2021), *Learning to Drop: Robust Graph Neural Network via Topological Denoising* (PTDNet). WSDM 2021.

---

## Open design questions (owner decides)

1. **The latent variable:** binary $a_{vu} \in \{0,1\}$, continuous trust in $[0,1]$, or a distribution over neighbors per node? How does it enter the GCN aggregation?
2. **The prior $p(a)$:** uniform, a fixed fraction of real edges, or built from $s(v,u)$ / $p(u \mid v)$?
3. **Inputs to $q_\phi(a_{vu} \mid \cdot)$:** the frozen VAE embeddings $z_v, z_u$? Raw features? GCN hidden states? Degree?
4. **The likelihood term:** what does $\mathbb{E}_q[\log p(\text{data} \mid a)]$ model? Training-node labels only, feature reconstruction, edge reconstruction, or a combination?
5. **Training:** jointly with the GCN, or alternating? Which gradient estimator for discrete $a$ (concept 4)?
6. **Fair comparison:** issue #3 asks that gains be credited to the weights, not the layer. Does that require running the variational weights in the *same* GCN layer as the $\epsilon = 1$ control, and which other controls are needed?
7. **How to tell it works:** AUROC / rank of $q_\phi$ on real vs injected edges (issue #5), plus accuracy against the controls at 0/10/20/40%. Sub-questions: are the injected-edge labels used for **evaluation only**, and how does training avoid seeing them? Is ranking per node or global? Which splits, rates and seeds?
8. **Scope and time:** is this the main method for the Dec 16 report, or a "future work" extension?
