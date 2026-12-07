
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from torch_geometric.utils import softmax


def plot_edge_similarity(
    embeddings,
    edge_index,
    edge_labels,
    tau=0.5,
    epsilon=0.1,
    save_dir="./results/edge_visualizations",
    title="Graph Edge Similarities",
    max_nodes=500,
    seed=42
):
    """
    Visualize edge similarities and final edge weights,
    distinguishing original and injected edges.

    Edge labels:
        0 = Real edge
        1 = Fake / injected edge

    Saves:
        1. Graph with real and fake edges distinguished.
        2. Stacked histogram of edge similarities.
        3. Stacked histogram of final edge weights.
        4. Boxplot comparing real and fake edge similarities.
    """

    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------------------
    # Move tensors to CPU
    # -----------------------------------------

    embeddings = embeddings.detach().cpu()
    edge_index = edge_index.detach().cpu()
    edge_labels = edge_labels.detach().cpu().long()

    source, target = edge_index

    if edge_labels.numel() != edge_index.size(1):
        raise ValueError(
            "edge_labels must have the same number "
            "of elements as edge_index has edges."
        )

    if not torch.all((edge_labels == 0) | (edge_labels == 1)):
        raise ValueError("edge_labels must contain only 0 and 1.")

    # -----------------------------------------
    # Calculate distance-based similarities
    # -----------------------------------------

    distances = torch.norm(
        embeddings[source] - embeddings[target],
        p=2,
        dim=1
    )

    sigma = distances.mean().clamp(min=1e-8)

    similarities = torch.exp(
        -distances.pow(2) / (2 * sigma.pow(2))
    )

    # -----------------------------------------
    # Calculate final edge weights
    # Same implementation as WeightedGCN
    # -----------------------------------------

    learned_weights = softmax(
        similarities / tau,
        target,
        num_nodes=embeddings.size(0)
    )

    degrees = torch.bincount(
        target,
        minlength=embeddings.size(0)
    ).float()

    uniform_weights = (
        1.0 / degrees[target].clamp(min=1)
    )

    weights = (
        (1 - epsilon) * learned_weights
        + epsilon * uniform_weights
    )

    # -----------------------------------------
    # Convert to NumPy
    # -----------------------------------------

    similarities_np = similarities.numpy()
    weights_np = weights.numpy()
    labels_np = edge_labels.numpy()

    source_np = source.numpy()
    target_np = target.numpy()

    real_mask = labels_np == 0
    fake_mask = labels_np == 1

    real_similarities = similarities_np[real_mask]
    fake_similarities = similarities_np[fake_mask]

    real_weights = weights_np[real_mask]
    fake_weights = weights_np[fake_mask]

    total_edges = len(labels_np)

    real_color = "steelblue"
    fake_color = "crimson"

    # -----------------------------------------
    # 1. Graph visualization
    # -----------------------------------------

    rng = np.random.default_rng(seed)

    num_nodes = embeddings.size(0)

    if num_nodes > max_nodes:
        selected_nodes = np.sort(
            rng.choice(
                num_nodes,
                size=max_nodes,
                replace=False
            )
        )
    else:
        selected_nodes = np.arange(num_nodes)

    selected_set = set(selected_nodes.tolist())

    G = nx.Graph()
    G.add_nodes_from(selected_nodes.tolist())

    # Store undirected edges only once.
    # Both directions must have the same label.

    edge_data = {}

    for i, (src, dst) in enumerate(
        zip(source_np, target_np)
    ):

        src = int(src)
        dst = int(dst)

        if src == dst:
            continue

        if src not in selected_set or dst not in selected_set:
            continue

        key = (min(src, dst), max(src, dst))

        label = int(labels_np[i])
        similarity = float(similarities_np[i])

        if key in edge_data:
            if edge_data[key]["label"] != label:
                raise ValueError(
                    f"Inconsistent labels for edge {key}"
                )
        else:
            edge_data[key] = {
                "label": label,
                "similarity": similarity
            }

    for (src, dst), attributes in edge_data.items():
        G.add_edge(
            src,
            dst,
            **attributes
        )

    fig, ax = plt.subplots(figsize=(13, 10))

    pos = nx.spring_layout(
        G,
        seed=seed,
        k=0.3,
        iterations=50
    )

    real_edges = [
        (u, v)
        for u, v, d in G.edges(data=True)
        if d["label"] == 0
    ]

    fake_edges = [
        (u, v)
        for u, v, d in G.edges(data=True)
        if d["label"] == 1
    ]

    # Draw nodes

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=35,
        node_color="lightgray",
        edgecolors="black",
        linewidths=0.3
    )

    # Real edges: colored by similarity

    if real_edges:

        real_edge_values = [
            G[u][v]["similarity"]
            for u, v in real_edges
        ]

        real_collection = nx.draw_networkx_edges(
            G,
            pos,
            edgelist=real_edges,
            ax=ax,
            edge_color=real_edge_values,
            edge_cmap=plt.cm.Blues,
            edge_vmin=0,
            edge_vmax=1,
            width=1.4,
            alpha=0.85
        )

        sm = plt.cm.ScalarMappable(
            cmap=plt.cm.Blues,
            norm=plt.Normalize(0, 1)
        )

        sm.set_array([])

        fig.colorbar(
            sm,
            ax=ax,
            label="Similarity of Real Edges",
            fraction=0.046,
            pad=0.04
        )

    # Fake edges: always red and dashed

    if fake_edges:

        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=fake_edges,
            ax=ax,
            edge_color=fake_color,
            style="dashed",
            width=1.8,
            alpha=0.9
        )

    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0], [0],
            color=real_color,
            linewidth=2,
            label="Real Edges"
        ),
        Line2D(
            [0], [0],
            color=fake_color,
            linewidth=2,
            linestyle="--",
            label="Fake Edges"
        )
    ]

    ax.legend(handles=legend_elements, loc="upper right")

    ax.set_title(
        title +
        "\nReal Edges = Similarity Color | Fake Edges = Red Dashed"
    )

    ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            save_dir,
            "edge_type_graph.pdf"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # 2. Stacked similarity histogram
    # -----------------------------------------

    plt.figure(figsize=(9, 5))

    bins = np.linspace(0, 1, 51)

    real_hist_weights = (
        np.ones(len(real_similarities))
        * 100 / total_edges
    )

    fake_hist_weights = (
        np.ones(len(fake_similarities))
        * 100 / total_edges
    )

    plt.hist(
        [real_similarities, fake_similarities],
        bins=bins,
        weights=[
            real_hist_weights,
            fake_hist_weights
        ],
        stacked=True,
        color=[real_color, fake_color],
        edgecolor="black",
        alpha=0.85,
        label=["Real Edges", "Fake Edges"]
    )

    plt.xlabel("Distance-based Similarity")
    plt.ylabel("Percentage of All Edges")

    plt.title(
        title + "\nSimilarity Distribution"
    )

    plt.xlim(0, 1)

    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            save_dir,
            "similarity_histogram.pdf"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # 3. Stacked final edge weight histogram
    # -----------------------------------------

    plt.figure(figsize=(9, 5))

    weight_bins = np.linspace(
        0,
        max(weights_np.max(), 1e-8),
        51
    )

    plt.hist(
        [real_weights, fake_weights],
        bins=weight_bins,
        weights=[
            np.ones(len(real_weights)) * 100 / total_edges,
            np.ones(len(fake_weights)) * 100 / total_edges
        ],
        stacked=True,
        color=[real_color, fake_color],
        edgecolor="black",
        alpha=0.85,
        label=["Real Edges", "Fake Edges"]
    )

    plt.xlabel("Final Edge Weight")
    plt.ylabel("Percentage of All Edges")

    plt.title(
        title + "\nFinal Edge Weight Distribution"
    )

    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            save_dir,
            "edge_weight_histogram.pdf"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # 4. Similarity comparison boxplot
    # -----------------------------------------

    plt.figure(figsize=(8, 5))

    box_data = [
        real_similarities,
        fake_similarities
    ]

    box = plt.boxplot(
        box_data,
        labels=["Real Edges", "Fake Edges"],
        patch_artist=True,
        showmeans=True,
        meanline=False
    )

    box["boxes"][0].set_facecolor(real_color)
    box["boxes"][1].set_facecolor(fake_color)

    for patch in box["boxes"]:
        patch.set_alpha(0.7)

    plt.ylabel("Distance-based Similarity")

    plt.title(
        title + "\nReal vs. Fake Edge Similarity"
    )

    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            save_dir,
            "similarity_boxplot.pdf"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -----------------------------------------
    # Print statistics
    # -----------------------------------------

    print(f"Edge visualizations saved to: {save_dir}")

    print(f"Total edges: {total_edges}")
    print(f"Real edges: {real_mask.sum()}")
    print(f"Fake edges: {fake_mask.sum()}")

    if len(real_similarities) > 0:
        print(
            f"Mean real similarity: "
            f"{real_similarities.mean():.4f}"
        )

    if len(fake_similarities) > 0:
        print(
            f"Mean fake similarity: "
            f"{fake_similarities.mean():.4f}"
        )

    if len(real_weights) > 0:
        print(
            f"Mean real weight: "
            f"{real_weights.mean():.4f}"
        )

    if len(fake_weights) > 0:
        print(
            f"Mean fake weight: "
            f"{fake_weights.mean():.4f}"
        )
