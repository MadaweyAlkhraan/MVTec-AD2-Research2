"""Controlled FID/KID: same preprocessing for real and generated images, real
reference = held-out validation/good images (NOT the GAN's training images),
more generated samples, and a noise-floor reference (train subset vs validation).

  python src/fid_controlled.py --data-root dataset --gen-root gan_generated --out results/fid_controlled.csv

With only 33-41 validation images FID is still biased [Chong & Forsyth 2020];
read KID (unbiased) next to FID and compare each GAN with the 'train-vs-val' floor.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from common import load_rgb
from lighting import category_root, image_files


def tensor(paths):
    return torch.stack([torch.from_numpy(load_rgb(p)).permute(2, 0, 1) for p in paths])  # float [0,1], 128x128


def dist(real, fake, dev):
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
    sub = max(2, min(len(real), len(fake), 30))
    kid = KernelInceptionDistance(feature=2048, subset_size=sub, normalize=True).to(dev)
    for m in (fid, kid):
        for i in range(0, len(real), 16): m.update(real[i:i + 16].to(dev), real=True)
        for i in range(0, len(fake), 16): m.update(fake[i:i + 16].to(dev), real=False)
    k_mean, k_std = kid.compute()
    return fid.compute().item(), k_mean.item(), k_std.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="dataset"); ap.add_argument("--gen-root", default="gan_generated")
    ap.add_argument("--categories", nargs="+", default=["fruit_jelly", "vial", "wallplugs"])
    ap.add_argument("--out", default="results/fid_controlled.csv"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args(); rows = []
    for c in a.categories:
        root = category_root(a.data_root, c)
        val = image_files(root / "validation") ; tr = image_files(root / "train" / "good")
        if not val:
            raise FileNotFoundError(f"no validation images for {c}")
        gen = image_files(Path(a.gen_root) / c)
        rv = tensor(val)
        rng = np.random.default_rng(0); sub = [tr[i] for i in rng.choice(len(tr), min(len(tr), 100), replace=False)]
        for name, fake in (("train_subset (noise floor)", tensor(sub)), ("gan", tensor(gen) if gen else None)):
            if fake is None: continue
            f, km, ks = dist(rv, fake, a.device)
            rows.append(dict(category=c, fake_set=name, n_real=len(val), n_fake=len(fake), FID=f, KID_mean=km, KID_std=ks))
            print(rows[-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
