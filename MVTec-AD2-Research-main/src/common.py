"""Shared torch code: seeding, models, datasets, scoring.  Matches the notebooks'
CNN autoencoder and (revised, 128x128) DCGAN architectures exactly."""
import random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from lighting import image_files
from metrics import topk_scores

SIZE = 128


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_rgb(path, size=SIZE, resample=Image.Resampling.BILINEAR):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), resample=resample)
        return np.asarray(im, dtype=np.float32) / 255.0


class CNNAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Generator(nn.Module):  # revised 128x128 DCGAN generator
    def __init__(self, latent_dim=100):
        super().__init__()
        ch = [512, 256, 128, 64, 32]
        layers = [nn.ConvTranspose2d(latent_dim, ch[0], 4, 1, 0), nn.BatchNorm2d(ch[0]), nn.ReLU(True)]
        for i in range(len(ch) - 1):
            layers += [nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(True)]
        layers += [nn.ConvTranspose2d(ch[-1], 3, 4, 2, 1), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, 1, 0))

    def forward(self, x):
        return self.model(x)


STD_AUG = transforms.Compose([
    transforms.Resize((SIZE, SIZE)), transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.5), transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15), transforms.ToTensor()])


class NormalImages(Dataset):
    """variant: baseline | standard_aug | gan_aug (real + synthetic from gan_dir)."""

    def __init__(self, real_paths, variant="baseline", gan_paths=()):
        self.real = list(real_paths); self.gan = list(gan_paths); self.variant = variant
        self.paths = self.real + (self.gan if variant == "gan_aug" else [])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        if self.variant == "standard_aug":
            with Image.open(p) as im:
                return STD_AUG(im.convert("RGB"))
        return torch.from_numpy(load_rgb(p)).permute(2, 0, 1).contiguous()


def train_ae(dataset, seed, epochs=5, batch_size=8, lr=1e-3, device="cpu"):
    """Returns model, per-epoch mean losses (learning curve), wall-clock seconds."""
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    model = CNNAutoencoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr); crit = nn.MSELoss()
    losses, t0 = [], time.perf_counter()
    for _ in range(epochs):
        model.train(); run = 0.0
        for x in loader:
            x = x.to(device); opt.zero_grad()
            loss = crit(model(x), x); loss.backward(); opt.step()
            run += loss.item() * x.size(0)
        losses.append(run / len(dataset))
    return model.eval(), losses, time.perf_counter() - t0


@torch.inference_mode()
def score_paths(model, paths, brightness=1.0, device="cpu", return_maps=False):
    rows, maps = [], []
    for p in paths:
        arr = np.clip(load_rgb(p) * brightness, 0.0, 1.0)
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        err = ((x - model(x)) ** 2).mean(dim=1).squeeze(0).cpu().numpy()
        rows.append(topk_scores(err))
        if return_maps:
            maps.append(err)
    return (rows, maps) if return_maps else rows
