"""Step 3: compare methods at matched KL rate. Descriptive only, nothing is selected here."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from core import Data, evaluate, rate_floors, train_vae, LATENT_DIM
from step1_experiments import FINAL_SEEDS, RESULTS, WORKERS
from step2_ablations import settings

SEEDS = FINAL_SEEDS[:5]
GRID = {"rate_budgeted": [0.05, 0.1, 0.2, 0.4, 0.8, 1.6],
        "uniform_fb": [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5],
        "beta_vae": [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]}


def energy_distance(a, b):
    mean_dist = lambda x, y: torch.cdist(x, y).mean()
    return float(2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b))


def job(args):
    method, value, seed = args
    torch.set_num_threads(1)
    data = Data()
    model = train_vae(data.x["train"], seed, **settings(method, value, data))
    row = {"method": method, "value": value, "seed": seed, **evaluate(model, data, "test")}
    # generation quality: curves decoded from the prior against the training curves
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        samples = model.decoder(torch.randn(1500, LATENT_DIM, generator=gen))
    real = data.x["train"][torch.randperm(len(data.x["train"]), generator=gen)[:1500]]
    row["prior_energy_distance"] = energy_distance(samples, real)
    print(method, value, seed, flush=True)
    return row


def main():
    jobs = [(m, v, s) for m, vals in GRID.items() for v in vals for s in SEEDS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        runs = pd.DataFrame(pool.map(job, jobs))
    runs.to_csv(RESULTS / "rate_curve_runs.csv", index=False)
    cols = ["total_kl", "curvature_recon_corr", "butterfly_rmse_bp",
            "overall_rmse_bp", "prior_energy_distance"]
    print(runs.groupby(["method", "value"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
