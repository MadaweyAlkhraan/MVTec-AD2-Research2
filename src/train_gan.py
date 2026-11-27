"""Seeded DCGAN (revised 128x128 recipe from Data_Preparation_Final.ipynb) with
per-epoch loss logging.  Trains on train/good only (never on test images).

  python src/train_gan.py --data-root dataset --category vial --seed 0 --epochs 50 --out gan_runs
  python src/train_gan.py --category vial --generate 300 --ckpt gan_runs/vial_seed0_G.pth --gen-out gan_generated

Generated PNGs are saved with a FIXED mapping (x+1)/2 -> [0,1]; the notebooks used
save_image(normalize=True), which min-max rescales each image separately and so
changes contrast of every real/fake image before FID.
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision.utils import save_image
from common import Generator, Discriminator, set_seed, load_rgb
from lighting import category_root, image_files


def train(a):
    set_seed(a.seed); dev = torch.device(a.device)
    root = category_root(a.data_root, a.category)
    paths = image_files(root / "train" / "good") or image_files(root / "train")
    data = torch.stack([torch.from_numpy(load_rgb(p) * 2 - 1).permute(2, 0, 1) for p in paths])
    g = torch.Generator().manual_seed(a.seed)
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch_size, shuffle=True, generator=g)
    G, D = Generator(a.latent).to(dev), Discriminator().to(dev)
    bce = nn.BCEWithLogitsLoss()
    oG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    log, t0 = [], time.perf_counter()
    for ep in range(1, a.epochs + 1):
        sd = sg = n = 0
        for real in loader:
            real = real.to(dev); b = real.size(0)
            fake = G(torch.randn(b, a.latent, 1, 1, device=dev))
            oD.zero_grad(set_to_none=True)
            ro, fo = D(real), D(fake.detach())
            lD = (bce(ro, torch.full_like(ro, 0.9)) + bce(fo, torch.zeros_like(fo))) / 2
            lD.backward(); oD.step()
            oG.zero_grad(set_to_none=True)
            for p in D.parameters(): p.requires_grad_(False)
            go = D(fake); lG = bce(go, torch.ones_like(go)); lG.backward(); oG.step()
            for p in D.parameters(): p.requires_grad_(True)
            sd += lD.item(); sg += lG.item(); n += 1
        log.append(dict(epoch=ep, loss_D=sd / n, loss_G=sg / n))
        print(a.category, ep, log[-1])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.category}_seed{a.seed}"
    torch.save(G.state_dict(), out / f"{tag}_G.pth")
    pd.DataFrame(log).assign(seconds_total=time.perf_counter() - t0).to_csv(out / f"{tag}_gan_log.csv", index=False)
    with torch.no_grad():
        G.eval(); save_image((G(torch.randn(16, a.latent, 1, 1, device=dev)) + 1) / 2, out / f"{tag}_samples.png", nrow=4)


def generate(a):
    set_seed(a.seed + 1000); dev = torch.device(a.device)
    G = Generator(a.latent).to(dev); G.load_state_dict(torch.load(a.ckpt, map_location=dev)); G.eval()
    d = Path(a.gen_out) / a.category; d.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for i in range(a.generate):
            img = ((G(torch.randn(1, a.latent, 1, 1, device=dev)) + 1) / 2).clamp(0, 1)
            save_image(img, d / f"gan_{i:04d}.png")
    print("wrote", a.generate, "images to", d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="dataset"); ap.add_argument("--category", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16); ap.add_argument("--latent", type=int, default=100)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default="gan_runs")
    ap.add_argument("--generate", type=int, default=0); ap.add_argument("--ckpt"); ap.add_argument("--gen-out", default="gan_generated")
    a = ap.parse_args()
    generate(a) if a.generate else train(a)
