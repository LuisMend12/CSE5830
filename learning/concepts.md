# What We Need to Know

The class concepts each part of the project depends on, in build order. Each entry gives the CSE 5830 lecture (with slide pages) and an MIT reading for more depth. Symbols are defined in [notation.md](notation.md); the full reading list is in [resources.md](resources.md).

These are background concepts. The design choices (architecture, loss, hyperparameters) are still ours to make and are recorded separately once decided.

---

## Part 1: Autoencoder ($x_v \to z_v$)

### 1. Latent variable models
**Concept.** We observe $x$, but assume it was produced by a hidden variable $z$. The *generative direction* goes $z \to x$ ("what data does this hidden cause produce?"). The *inference direction* goes $x \to z$ ("given the data, what hidden cause is likely?").
**Why it matters here.** Our encoder runs the inference direction: from a paper's words $x_v$ it produces a hidden summary $z_v$ of its content. The decoder runs the generative direction.
**Class:** Lec 15 (MAP & LVM) pp. 31–34; Lec 16 p. 3 (review). **MIT:** 6.7960 Lec 15.

### 2. Autoencoders
**Concept.** A feed-forward network trained to output its own input. The input $x$ passes through a narrow middle layer (the *bottleneck*) and is then reconstructed as $\hat{x}$. Because the bottleneck is small, the network has to keep the information that matters most for rebuilding $x$.
**Why it matters here.** $z_v$ is that bottleneck layer. Its size and what it keeps decide whether similar papers get similar $z$'s.
**Class:** Lec 17 (DBM & VAE) p. 27. **MIT:** 6.7960 Lec 11 (reconstruction-based representation learning).

### 3. Reconstruction loss as a likelihood
**Concept.** The reconstruction loss is the negative log-likelihood of $x$ under a distribution $p(x \mid z)$ that the decoder outputs. So choosing a loss is the same as choosing an assumption about the data. That choice should match the data: what values it can take (real, binary, counts) and how they're spread out.
**Why it matters here.** $x_v$ is binary and sparse (mostly zeros). Our loss has to reflect that. **Open decision.**
**Class:** Lec 16 p. 7 (dataset likelihood); Lec 17 p. 34 (reconstruction term). **MIT:** 6.7960 Lec 11.

### 4. Training a neural network
**Concept.** Forward a batch through the network, compute the loss, backpropagate gradients, update the weights, and repeat. Activation functions (sigmoid, tanh, ReLU) add nonlinearity and control the output range.
**Why it matters here.** The decoder's output activation has to produce values that make sense for the likelihood chosen in concept 3.
**Class:** Lec 17 p. 26 (training loop) and the activation-function slides. **MIT:** 6.7960 Lec 1.

### 5. Geometry of the latent space
**Concept.** We *want* a latent space where nearby points correspond to similar inputs, so that distance in $z$-space reflects similarity in content. A plain autoencoder is only trained to reconstruct its input, so it doesn't guarantee this. It's an assumption we have to check.
**Why it matters here.** This is the property $s(v,u)$ relies on. If our $Z$ doesn't have it, cosine similarity can't tell real neighbors from fake ones. Checking it is issue #5.
**Class:** Lec 17 p. 28, pp. 41–43. **MIT:** 6.7960 Lec 15.

### 6. VAE (optional extension)
**Concept.** A variational autoencoder makes $z$ random: the encoder outputs a distribution $q(z \mid x)$, and training maximizes the ELBO, which is the reconstruction term minus $\mathrm{KL}(q(z\mid x)\,\|\,p(z))$. The KL term pulls each $q(z \mid x)$ toward the prior $p(z)$. The *intended* effect is a smoother, more organized latent space, but that isn't guaranteed.
**Why it matters here.** This is the README's "VAE extension". If it does give a smoother latent space, the similarity scores could be more reliable. That would need to be checked, not assumed.
**Class:** Lec 17 pp. 29–34. **MIT:** 6.7960 Lec 15.

---

## Part 2: Neighbor scores and weights ($s(v,u)$, $p(u \mid v)$)

### 7. Conditional distributions
**Concept.** $p(u \mid v)$ is a distribution over $u$ for a *fixed* $v$: its values are non-negative and sum to 1 over the possible $u$.
**Why it matters here.** For each node $v$, $p(\cdot \mid v)$ is a distribution over its observed neighbors $\mathcal{N}(v)$.
**Class:** Lec 2 (Foundation: probability and graphs).

### 8. Gibbs distribution, energy, and temperature (= softmax)
**Concept.** A Gibbs (Boltzmann) distribution gives state $i$ probability proportional to $\exp(-E(i))$, normalized over all states. $E$ is the *energy*: lower energy means more likely.
**Why it matters here.** The softmax part of $p(u \mid v)$ is a Gibbs distribution over neighbors with energy $E(u) = -s(v,u)/\tau$, so more similar neighbors are more likely. The temperature $\tau$ scales the energies: small $\tau$ puts almost all the mass on the most similar neighbor, and large $\tau$ flattens the weights toward uniform.
**Class:** Lec 10 (Gibbs distribution slides); Lec 16 p. 13 (energy-based models, "probability of state $i$"). **MIT:** 6.438 lecture notes (Gibbs distributions / undirected models).

### 9. Mixture distributions
**Concept.** A mixture combines component distributions with weights that sum to 1: $p = \sum_k \pi_k\, p_k$.
**Why it matters here.** $p(u \mid v)$ is a two-component mixture. The softmax component has weight $1-\epsilon$ and the uniform component has weight $\epsilon$. The uniform component guarantees every neighbor some probability.
**Class:** Lec 16 pp. 4–6 (mixture models, GMM), p. 11 (mixture weights).

---

## Part 3: Weighted GCN (aggregation)

### 10. Message passing on graphs
**Concept.** In message passing, nodes send messages to their neighbors and combine what they receive. Two versions matter here, and they work differently:
- **Belief propagation (class):** messages are probability beliefs, computed from the model's factors. They're updated over and over until they stop changing (calibration), which gives the node marginals.
- **GCN layer (our model):** each node takes a weighted combination of its neighbors' feature vectors, then applies a learned transformation. It's one fixed step per layer, with no iterating until it settles. The weights come from training on labels, not from probabilistic inference.

**Why it matters here.** Our weighted GCN changes how node $v$ combines the messages from $\mathcal{N}(v)$: each message is weighted by $p(u \mid v)$. BP is the PGM idea closest to this, which helps explain the method in class terms, but our model is not running BP.
**Class:** Lec 10 pp. 4–11 (clique-tree message passing); Lec 12 (BP and inference). **MIT:** 6.7960 Lec 5 (graphs); 6.438 (sum-product / BP).

### 11. Conditional random fields (related view)
**Concept.** A CRF models labels $Y$ given known features $X$ as $p(Y \mid X)$ using factors on nodes and edges.
**Why it matters here.** Node classification on Cora predicts labels $Y$ from features $X$ and the graph. A CRF is a *related* PGM for that kind of task: it predicts labels from features using explicit node and edge factors. Our method is a GCN, not a CRF, but the comparison can help frame the project in PGM terms in the report.
**Class:** Lec 6 (Markov networks & CRFs).
