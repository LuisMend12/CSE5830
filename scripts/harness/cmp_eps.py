import sys
import pandas as pd

a_base, b_base = sys.argv[1], sys.argv[2]
for d in ["WikiCS", "PubMed"]:
    a = pd.read_csv(f"{a_base}/results_{d}/raw_results.csv")
    b = pd.read_csv(f"{b_base}/results_{d}_eps1/raw_results.csv")
    pa = a.pivot_table(index=["edge_rate", "seed"], columns="model", values="accuracy")
    pb = b.pivot_table(index=["edge_rate", "seed"], columns="model", values="accuracy")
    std_same = (pa["Standard GCN"] - pb["Standard GCN"]).abs().max()
    print(f"== {d}  (max |standard GCN diff| between runs: {std_same:.2e})")
    s = pb.groupby(level=0).agg(["mean", "std"]) * 100
    print("eps=1  ", " | ".join(f"{r:.1f}:{m:.1f}±{e:.1f}" for r, m, e in
          zip(s.index, s[("Weighted GCN", "mean")], s[("Weighted GCN", "std")])))
    d01 = (pa["Weighted GCN"] - pb["Weighted GCN"]) * 100
    g = d01.groupby(level=0)
    print("eps0.1 - eps1 (pp):")
    print(pd.DataFrame({"mean": g.mean().round(2), "sd": g.std().round(2),
                        "n_pos": g.apply(lambda v: (v > 0).sum())}).T.to_string())
    d1s = (pb["Weighted GCN"] - pb["Standard GCN"]) * 100
    print("eps1 - standard (pp):", " ".join(f"{v:+.1f}" for v in d1s.groupby(level=0).mean()))
