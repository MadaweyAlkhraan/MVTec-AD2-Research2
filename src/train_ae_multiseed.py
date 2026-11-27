"""Multi-seed CNN-AE experiments (fills the 'uncertainty across seeds' and
'learning curves' gaps).  Variants: baseline | standard_aug | gan_aug.

Example (CPU is enough; ~minutes per run):
  python src/train_ae_multiseed.py --data-root dataset --out results/multiseed \
      --variants baseline standard_aug --seeds 0 1 2 3 4
  # after train_gan.py --generate ... :
  python src/train_ae_multiseed.py --variants baseline gan_aug --gan-root gan_generated --gan-ratio 1.0

Outputs in --out: losses.csv (per-epoch curves), scores.csv (per image, incl.
lighting tag), summary.csv (per run AUROC for MSE/top-k and brightness gains),
summary_mean_std.csv.  The test set is NEVER used for training or early stopping.
"""
import argparse, json, platform
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from common import NormalImages, train_ae, score_paths
from lighting import category_root, image_files, parse_condition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="dataset")
    ap.add_argument("--categories", nargs="+", default=["fruit_jelly", "vial", "wallplugs"])
    ap.add_argument("--variants", nargs="+", default=["baseline", "standard_aug"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--gan-root", default="gan_generated")
    ap.add_argument("--gan-ratio", type=float, default=1.0, help="synthetic images per real image (gan_aug)")
    ap.add_argument("--brightness", nargs="+", type=float, default=[0.75, 1.0, 1.25])
    ap.add_argument("--out", default="results/multiseed")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps({
        "python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
        "processor": platform.processor(), "args": vars(a)}, indent=2))
    loss_rows, score_rows, sum_rows = [], [], []
    for cat in a.categories:
        root = category_root(a.data_root, cat)
        real = image_files(root / "train" / "good") or image_files(root / "train")
        good, bad = image_files(root / "test_public" / "good"), image_files(root / "test_public" / "bad")
        test = good + bad; labels = np.array([0] * len(good) + [1] * len(bad))
        conds = [parse_condition(p) for p in test]
        for variant in a.variants:
            gan = []
            if variant == "gan_aug":
                gan = image_files(Path(a.gan_root) / cat)[: int(round(a.gan_ratio * len(real)))]
                if not gan:
                    raise FileNotFoundError(f"no generated images in {a.gan_root}/{cat}; run train_gan.py --generate")
            for seed in a.seeds:
                ds = NormalImages(real, variant, gan)
                model, losses, secs = train_ae(ds, seed, a.epochs, device=a.device)
                for e, l in enumerate(losses, 1):
                    loss_rows.append(dict(category=cat, variant=variant, seed=seed, epoch=e, loss=l))
                row = dict(category=cat, variant=variant, seed=seed, n_train=len(ds), train_seconds=round(secs, 1),
                           final_loss=losses[-1])
                for b in a.brightness:
                    sc = score_paths(model, test, brightness=b, device=a.device)
                    for rule in ("mse", "top1", "top5", "top10"):
                        v = np.array([r[rule] for r in sc])
                        key = rule if b == 1.0 else f"{rule}_x{b}"
                        row[f"auroc_{key}"] = roc_auc_score(labels, v)
                        if b == 1.0 and rule in ("mse", "top1"):
                            for p, y, c, s in zip(test, labels, conds, v):
                                score_rows.append(dict(category=cat, variant=variant, seed=seed, rule=rule,
                                                       path=str(p), label=int(y), condition=c, score=float(s)))
                sum_rows.append(row)
                print(cat, variant, seed, {k: round(v, 4) for k, v in row.items() if k.startswith("auroc_") and "x" not in k})
                pd.DataFrame(sum_rows).to_csv(out / "summary.csv", index=False)  # checkpoint progress
    pd.DataFrame(loss_rows).to_csv(out / "losses.csv", index=False)
    pd.DataFrame(score_rows).to_csv(out / "scores.csv", index=False)
    s = pd.DataFrame(sum_rows); s.to_csv(out / "summary.csv", index=False)
    cols = [c for c in s.columns if c.startswith("auroc_")]
    agg = s.groupby(["category", "variant"])[cols].agg(["mean", "std"]); agg.to_csv(out / "summary_mean_std.csv")
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()
