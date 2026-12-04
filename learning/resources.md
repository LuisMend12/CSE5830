# Resources

Reading for each part of the project. **MIT OpenCourseWare comes first** because it goes deeper. The CSE 5830 course files follow as a second source. Topic notes link back here.

MIT links are public. The course files are on the course site; the paths shown are where Luis keeps them locally (under `Fall2026/cse5830-prob-graph-analysis/`).

## Autoencoders (step 1: learning $z_v = f_\theta(x_v)$)

| Source | What it covers |
|---|---|
| **MIT 6.7960 Deep Learning (Fall 2024), [Lec 11: Representation Learning, Reconstruction-Based](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/resources/mit6_7960f24_lec11_mp4/)** | Autoencoders, the bottleneck, and reconstruction losses. **The main reference for our autoencoder.** |
| **MIT 6.7960, [Lec 15: Generative Models](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/resources/mit6_7960f24_lec15_mp4/)** ([slides PDF](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/mit6_7960_f24_lec15.pdf)) | Plain autoencoder vs. VAE, latent variables, Gaussian bottleneck. Relevant to the README's "VAE extension." |
| CSE 5830 `lectures/Lec17_DBM and VAE.pdf` | Course version of the VAE material. |
| CSE 5830 `lectures/week10/Lec15_MAP&LVM.pdf`, `Lec16_LVM, RBM, DBN.pdf` | Latent variable models: the probabilistic view of "encode to a hidden $z$." |

## Graph neural networks and message passing (step 4: the GCN)

| Source | What it covers |
|---|---|
| **MIT 6.7960, [Lec 05: Architectures: Graphs](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/resources/mit6_7960f24_lec05_mp4/)** | GNNs as message passing, links to MLPs/CNNs, limits on expressive power. |
| MIT 6.7960 reading: [A Gentle Introduction to Graph Neural Networks](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/external-resources/a-gentle-introduction-to-graph-neural-networks_ccab3767-eacb-4da5-8349-c9e5e918e75c/) | Visual intro to aggregation over $\mathcal{N}(v)$. |
| MIT 6.7960 reading: [How Powerful Are Graph Neural Networks?](https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/external-resources/how-powerful-are-graph-neural-networks_838360e8-b532-4cb0-9ce6-d864e414e93a/) | Why the choice of aggregation (sum / mean / weighted) matters. |
| Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks* | The baseline GCN. |

## Probabilistic graphical models (the "probabilistic" side of the weighting)

| Source | What it covers |
|---|---|
| **MIT 6.438 Algorithms for Inference (Fall 2014), [lecture notes](https://ocw.mit.edu/courses/6-438-algorithms-for-inference-fall-2014/pages/lecture-notes/)** | Graphical model types, elimination, sum-product / belief propagation, loopy BP, learning from data. Belief propagation is the classic example of messages passed along edges, which is the PGM counterpart to GCN aggregation. |
| MIT 6.438, [Lecture 1 notes](https://ocw.mit.edu/courses/6-438-algorithms-for-inference-fall-2014/resources/mit6_438f14_lec1/) | Intro and notation for graphical models. |
| CSE 5830 `lectures/week6/Lec10_BeliefPropagation.pdf`, `week7/Lec12_BeliefPropagation and Inference.pdf` | Course version of message passing on graphs. |
| CSE 5830 `additional_readings/KollerFriedman.pdf` | Koller & Friedman, *Probabilistic Graphical Models*. Full reference text. |

## Course logistics

- CSE 5830 `Syllabus_CSE5830_PGM_Fall 2026(1).pdf`: project requirements (final presentation Dec 7/9, final report in IEEE format, 5 pages, by Dec 16).
