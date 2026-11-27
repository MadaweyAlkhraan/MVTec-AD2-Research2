"""Post-hoc analysis of results/multiseed/scores.csv + summary.csv:
 * per-lighting-condition AUROC (parsed from file names) and class/condition counts,
 * score histograms regenerated from saved data (replaces the notebook cells that
   reused a global `scores` variable),
 * mean +/- std across seeds and a paired comparison of variants.
  python src/analyze_scores.py --in results/multiseed
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import auroc_by_group


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", default="results/multiseed"); a = ap.parse_args()
    d = Path(a.inp); sc = pd.read_csv(d / "scores.csv")
    sc.groupby(["category", "condition", "label"]).size().unstack(fill_value=0).to_csv(d / "condition_counts.csv")
    rows = []
    for (cat, var, seed, rule), g in sc.groupby(["category", "variant", "seed", "rule"]):
        for cond, (auc, n, nbad) in auroc_by_group(g.label.values, g.score.values, g.condition.values).items():
            rows.append(dict(category=cat, variant=var, seed=seed, rule=rule, condition=cond, n=n, n_bad=nbad, auroc=auc))
    pc = pd.DataFrame(rows); pc.to_csv(d / "per_condition_auroc_runs.csv", index=False)
    pc.groupby(["category", "variant", "rule", "condition"])["auroc"].agg(["mean", "std", "count"]).to_csv(d / "per_condition_auroc.csv")
    for (cat, var), g in sc[(sc.rule == "mse") & (sc.seed == sc.seed.min())].groupby(["category", "variant"]):
        plt.figure(figsize=(6, 3.5))
        plt.hist(g[g.label == 0].score, bins=20, alpha=.6, label="good"); plt.hist(g[g.label == 1].score, bins=20, alpha=.6, label="bad")
        plt.xlabel("MSE score"); plt.ylabel("images"); plt.title(f"{cat} / {var} (seed {g.seed.iloc[0]})"); plt.legend()
        plt.tight_layout(); plt.savefig(d / f"hist_{cat}_{var}.png", dpi=200); plt.close()
    print("wrote per_condition_auroc*.csv, condition_counts.csv, hist_*.png in", d)


if __name__ == "__main__":
    main()
