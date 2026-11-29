"""Shared data, model, training and evaluation code."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "treasury_yields.csv"

SERIES = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3",
          "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]
LABELS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
I2Y, I5Y, I10Y = 4, 6, 8

LATENT_DIM = 16
HIDDEN = (128, 64)
EPOCHS = 500
BATCH = 128
LR = 1e-3


def load_yields():
    """Daily yields in percent; downloaded once, then read from the cached CSV."""
    if not DATA_CSV.exists():
        frames = []
        for sid in SERIES:
            url = ("https://fred.stlouisfed.org/graph/fredgraph.csv"
                   f"?id={sid}&cosd=2006-01-01&coed=2026-11-01")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text), na_values=".")
            df.columns = ["date", sid]
            frames.append(df.set_index("date"))
        out = pd.concat(frames, axis=1).dropna()
        out.columns = LABELS
        DATA_CSV.parent.mkdir(exist_ok=True)
        out.to_csv(DATA_CSV)
    return pd.read_csv(DATA_CSV, index_col="date")


class Data:
    """Chronological 70/10/20 split; scaler and PCA see the training rows only."""

    def __init__(self):
        df = load_yields()
        raw = df.values.astype(np.float64)
        n = len(raw)
        i_val, i_test = int(n * 0.7), n - int(np.ceil(n * 0.2))
        self.slices = {"train": slice(0, i_val), "val": slice(i_val, i_test),
                       "test": slice(i_test, n)}
        self.dates = {k: (df.index[s][0], df.index[s][-1]) for k, s in self.slices.items()}
        self.raw = {k: raw[s] for k, s in self.slices.items()}
        self.mean = self.raw["train"].mean(0)
        self.scale = self.raw["train"].std(0)
        self.x = {k: torch.tensor((v - self.mean) / self.scale, dtype=torch.float32)
                  for k, v in self.raw.items()}

        train = (self.raw["train"] - self.mean) / self.scale
        _, s, vt = np.linalg.svd(train - train.mean(0), full_matrices=False)
        self.eigenvalues = s ** 2 / (len(train) - 1)
        self.components = vt

    def to_percent(self, x_scaled):
        return x_scaled * self.scale + self.mean

    def pca_reconstruct(self, split, k):
        v = self.components[:k]
        x = self.x[split].numpy().astype(np.float64)
        return self.to_percent(x @ v.T @ v)


def rate_floors(eigenvalues, eps_sq, latent_dim=LATENT_DIM):
    floors = np.zeros(latent_dim)
    floors[: len(eigenvalues)] = 0.5 * np.log1p(eigenvalues / eps_sq)
    return floors


class VAE(nn.Module):
    def __init__(self, input_dim=11, hidden=HIDDEN, latent_dim=LATENT_DIM):
        super().__init__()
        enc, prev = [], input_dim
        for h in hidden:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.encoder = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(prev, latent_dim)
        self.fc_logvar = nn.Linear(prev, latent_dim)
        dec, prev = [], latent_dim
        for h in reversed(hidden):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decoder(z), mu, logvar


def kl_per_dim(mu, logvar):
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())


def beta_at(schedule, epoch):
    if schedule == "linear":
        return min(1.0, epoch / (EPOCHS // 3))
    if schedule == "cyclical":
        cycle = EPOCHS / 4
        return min(1.0, (epoch % cycle) / cycle / 0.5)
    return 1.0


def train_vae(x, seed, schedule="none", floors=None, beta=1.0, epochs=EPOCHS):
    """floors: per-dimension KL floors in nats (free bits), or None for plain KL."""
    torch.manual_seed(seed)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    floor_t = None if floors is None else torch.tensor(floors, dtype=torch.float32)

    for epoch in range(epochs):
        anneal = beta_at(schedule, epoch)
        for idx in torch.randperm(len(x)).split(BATCH):
            xb = x[idx]
            recon, mu, logvar = model(xb)
            rec = (recon - xb).pow(2).sum() / len(xb)
            kl = kl_per_dim(mu, logvar).mean(0)
            if floor_t is None:
                reg = anneal * beta * kl.sum()
            elif schedule == "cyclical":
                reg = floor_t.sum() + anneal * (kl - floor_t).clamp(min=0).sum()
            else:
                reg = torch.maximum(kl, floor_t).sum()
            opt.zero_grad()
            (rec + reg).backward()
            opt.step()
    model.eval()
    return model


def butterfly(curves):
    return 2 * curves[..., I5Y] - curves[..., I2Y] - curves[..., I10Y]


def rmse_bp(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) * 100)


def reconstruction_metrics(data, split, recon_pct):
    true = data.raw[split]
    v3 = data.components[2]
    pc3_true = ((true - data.mean) / data.scale) @ v3
    pc3_rec = ((recon_pct - data.mean) / data.scale) @ v3
    return {
        "overall_rmse_bp": rmse_bp(true, recon_pct),
        "butterfly_rmse_bp": rmse_bp(butterfly(true), butterfly(recon_pct)),
        # how much real curvature survives the trip through the decoder
        "curvature_recon_corr": float(np.corrcoef(pc3_true, pc3_rec)[0, 1]),
    }


@torch.no_grad()
def factor_dims(model, data, n_sigma=2.0):
    """For each PCA factor, the latent dim whose sweep moves the *output* most along it."""
    mu, _ = model.encode(data.x["train"])
    centre, std = mu.mean(0), mu.std(0)
    effect = np.zeros((LATENT_DIM, 3))
    for d in range(LATENT_DIM):
        z = centre.repeat(2, 1)
        z[0, d] -= n_sigma * std[d]
        z[1, d] += n_sigma * std[d]
        out = model.decoder(z).numpy()
        effect[d] = data.components[:3] @ (out[1] - out[0])
    return np.abs(effect).argmax(0), effect


@torch.no_grad()
def evaluate(model, data, split):
    """Deterministic: reconstructs from the posterior mean, no sampling noise."""
    mu, logvar = model.encode(data.x[split])
    recon = data.to_percent(model.decoder(mu).numpy())
    kl = kl_per_dim(mu, logvar).mean(0)
    dims, effect = factor_dims(model, data)
    out = reconstruction_metrics(data, split, recon)
    out["active_units"] = int((mu.var(0) > 0.01).sum())
    out["total_kl"] = float(kl.sum())
    out["curvature_dim"] = int(dims[2])
    out["curvature_effect"] = float(abs(effect[dims[2], 2]))
    return out
