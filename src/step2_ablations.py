"""Step 2: wider search ranges, beta-VAE baseline and equal-budget ablations."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from core import Data, evaluate, rate_floors, train_vae, LATENT_DIM
from step1_experiments import (FINAL_SEEDS, MODELS, RESULTS, SELECT_BY,
                               TUNE_SEEDS, WORKERS)


def settings(method, value, data):
    """Training arguments for a method at one hyperparameter value."""
    if method == "rate_budgeted":
        return {"floors": rate_floors(data.eigenvalues, value)}
    if method == "cyclical_rb":
        return {"schedule": "cyclical", "floors": rate_floors(data.eigenvalues, value)}
    if method == "uniform_fb":
        return {"floors": np.full(LATENT_DIM, value)}
    if method == "beta_vae":
        return {"beta": value}
    # ablations: `value` is a total budget in nats, split equally
    k = {"equal_split_3": 3, "equal_split_16": LATENT_DIM}[method]
    floors = np.zeros(LATENT_DIM)
    floors[:k] = value / k
    return {"floors": floors}


def job(args):
    stage, method, value, seed = args
    torch.set_num_threads(1)
    data = Data()
    model = train_vae(data.x["train"], seed, **settings(method, value, data))
    row = {"method": method, "value": value, "seed": seed}
    if stage == "tune":
        row.update(evaluate(model, data, "val"))
    else:
        row.update(evaluate(model, data, "test"))
        torch.save({"state_dict": model.state_dict(), "method": method,
                    "seed": int(seed), "value": float(value)},
                   MODELS / f"{method}_v{value:.4g}_seed{seed}.pt")
    print(f"{stage} {method} value={value:.4g} seed={seed} "
          f"butterfly={row[SELECT_BY]:.2f}", flush=True)
    return row


def main():
    data = Data()
    new_grid = {"rate_budgeted": [0.4, 0.8, 1.6],
                "cyclical_rb": [0.4, 0.8],
                "uniform_fb": [0.75, 1.0, 1.5],
                "beta_vae": [0.05, 0.1, 0.25, 0.5]}

    old = pd.read_csv(RESULTS / "tuning_validation.csv")
    old["value"] = old["eps_sq"].fillna(old["lam"])

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [("tune", m, v, s) for m, vals in new_grid.items()
                for v in vals for s in TUNE_SEEDS]
        new = pd.DataFrame(pool.map(job, jobs))
        tuning = pd.concat([old[new.columns], new])
        tuning.to_csv(RESULTS / "tuning_validation_all.csv", index=False)

        means = tuning.groupby(["method", "value"])[SELECT_BY].mean()
        chosen = {m: float(means[m].idxmin()) for m in new_grid}
        print("selected", chosen, flush=True)

        budget = float(rate_floors(data.eigenvalues, chosen["rate_budgeted"]).sum())
        print(f"rate-budgeted total budget {budget:.3f} nats", flush=True)
        runs = dict(chosen, equal_split_3=budget, equal_split_16=budget)
        jobs = [("final", m, v, s) for m, v in runs.items() for s in FINAL_SEEDS]
        pd.DataFrame(pool.map(job, jobs)).to_csv(RESULTS / "step2_test_runs.csv",
                                                 index=False)

    out = pd.read_csv(RESULTS / "step2_test_runs.csv")
    cols = ["overall_rmse_bp", "butterfly_rmse_bp", "curvature_recon_corr",
            "active_units", "total_kl"]
    print(out.groupby("method", sort=False)[cols].agg(["mean", "std"]).round(3)
          .T.to_string())


if __name__ == "__main__":
    main()
