# Notation

Every symbol used in the project README and these notes. New symbols get added here when they first appear.

## Graph

| Symbol | Meaning |
|---|---|
| $G = (V, E)$ | The citation graph. $V$ is the set of papers (nodes) and $E$ the set of citation links (edges). Cora has $\lvert V \rvert = 2708$. The edge count depends on how you count: our PyG loader has 10,556 directed entries, which is **5278** unique undirected edges. The README and published papers report **5429**. Which one counts as "the original edge count" is an open decision (see [log.md](log.md)). |
| $v, u, w$ | Nodes (papers). By convention $v$ is the node being updated, $u$ is one of its neighbors, and $w$ is a dummy index that runs over all of $v$'s neighbors inside a sum. |
| $\mathcal{N}(v)$ | The observed neighbors of $v$: every node $u$ with an edge $(v,u)$ in the graph we train on. After edge injection, this includes the fake neighbors too. |
| $\lvert \mathcal{N}(v) \rvert$ | The degree of $v$, i.e. how many observed neighbors it has. |
| $r$ | Edge-injection rate: the number of fake edges added, as a fraction of the original edge count ($r \in \{0, 0.1, 0.2, 0.4\}$). |

## Features and autoencoder

| Symbol | Meaning |
|---|---|
| $x_v$ | Feature vector of paper $v$: a binary bag-of-words vector of length 1433. Entry $i$ is 1 if word $i$ from the vocabulary appears in the paper. |
| $f_\theta$ | The encoder half of the autoencoder, with learnable parameters $\theta$. It maps $x_v$ to a lower-dimensional vector. |
| $z_v = f_\theta(x_v)$ | Embedding (latent code) of paper $v$. It depends only on $v$'s own features, not on the graph. |
| $\hat{x}_v$ | The decoder's reconstruction of $x_v$ (its output when given $z_v$). |
| $p(x \mid z)$ | The distribution over inputs that the decoder defines; the reconstruction loss is $-\log p(x_v \mid z_v)$. |
| $q(z \mid x)$, $p(z)$ | (VAE only) The encoder's distribution over $z$ given $x$, and the prior over $z$. |
| $\mathrm{KL}(q \,\|\, p)$ | Kullback–Leibler divergence: how far distribution $q$ is from $p$ (always $\ge 0$; 0 only when they are equal). |
| $\theta$ | Autoencoder parameters. They are trained first and then **frozen** (kept fixed) while the GCN trains. |

## Neighbor weighting

| Symbol | Meaning |
|---|---|
| $s(v,u)$ | Cosine similarity of the embeddings $z_v$ and $z_u$: $\dfrac{z_v^\top z_u}{\lVert z_v\rVert_2 \lVert z_u\rVert_2}$. It ranges from $-1$ to $1$; higher means more similar content. It is undefined if $z_v$ or $z_u$ is the zero vector; how to handle that case is an open implementation detail. |
| $z_v^\top z_u$ | Dot product of the two embeddings. |
| $\lVert z \rVert_2$ | Euclidean (L2) length of a vector $z$. |
| $\tau$ | Temperature ($\tau > 0$). Small $\tau$ makes the softmax concentrate weight on the most similar neighbors; large $\tau$ spreads it more evenly. |
| $\epsilon$ | Uniform mixing weight ($0 < \epsilon \le 1$). It gives each neighbor at least $\epsilon / \lvert\mathcal{N}(v)\rvert$ weight, so no observed neighbor is ignored completely. $\epsilon = 1$ gives plain uniform averaging. |
| $p(u \mid v)$ | Weight that node $v$ gives to the message from neighbor $u$. For each $v$ these weights are $\ge 0$ and sum to 1 over $\mathcal{N}(v)$, so they form a probability distribution over $v$'s neighbors. |
| $\exp(\cdot)$ | Exponential function, used in the softmax. |
| $E(u)$ | Energy of neighbor $u$ in the Gibbs-distribution view: $E(u) = -s(v,u)/\tau$. Lower energy means higher weight. |
| $\pi_k$ | Mixture weight of component $k$ (non-negative, summing to 1). In $p(u \mid v)$: $1-\epsilon$ (softmax part) and $\epsilon$ (uniform part). |

## Variational weights extension (proposal, see [variational-weights.md](variational-weights.md))

| Symbol | Meaning |
|---|---|
| $a_{vu}$ | Hidden variable for edge $(v,u)$: whether the edge is real, or how much to trust it. Binary or continuous is an open choice. |
| $p(a)$ | Prior over the edge variables, before seeing the data. |
| $q_\phi(a_{vu} \mid \cdot)$ | Variational posterior over $a_{vu}$, produced by an inference network with parameters $\phi$. |
| $\phi$ | Parameters of that inference network (distinct from the autoencoder parameters $\theta$). |
| $\mathbb{E}_q[\cdot]$ | Expectation under the distribution $q$. |

## Layers and the symmetric-layer proposal (see [control-analysis.md](control-analysis.md), [symmetric-vae-layer.md](symmetric-vae-layer.md))

| Symbol | Meaning |
|---|---|
| $h_v$, $h_v'$ | Representation of node $v$ entering a layer, and after it. In the first layer $h_v = x_v$. |
| $d_v$ | Degree of node $v$ (number of neighbors) in the current graph, injected edges included. |
| $W$, $b$ | Weight matrix and bias of a `GCNConv` layer. |
| $W_{\text{self}}$, $W_{\text{nbr}}$ | Separate weight matrices for the node's own features and for the aggregated neighbor messages in the weighted layer (no bias). |
| $\Theta$ | Weight matrix of `GCNConv` in PyG's documentation notation (same role as $W$). |
| $A$, $D$ | Adjacency matrix and diagonal degree matrix of the graph. |
| $\tilde A$, $\tilde D$ | $\tilde A = A + I$ (self-loop on every node) and its degree matrix. |
| $e_{u,v}$ | Edge weight on the edge from $u$ to $v$ passed to `GCNConv` as `edge_weight`. In the proposal it would be computed from the VAE embeddings; the formula is an open design decision. |
| $\hat d_v$ | Weighted degree used by `GCNConv`: $\hat d_v = 1 + \sum_{u \in \mathcal N(v)} e_{u,v}$ (the $1$ is the self-loop's weight). |

## Open notation

- **"Importance correction"** (named in the ablation) isn't defined in the README yet. We'll add it here once we decide what it means.
