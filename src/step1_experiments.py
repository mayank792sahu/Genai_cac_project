"""Step 1: tune on validation, then report 10-seed test results."""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from core import (ROOT, Data, evaluate, rate_floors, reconstruction_metrics,
                  train_vae, LATENT_DIM)

RESULTS = ROOT / "results" / "v2"
MODELS = ROOT / "models" / "v2"

WORKERS = 8
TUNE_SEEDS = [42, 123, 7]
FINAL_SEEDS = [42, 123, 7, 0, 1, 2, 3, 4, 5, 6]
EPS_GRID = [0.025, 0.05, 0.1, 0.2]
LAMBDA_GRID = [0.1, 0.2, 0.3, 0.5]
# Chosen before running: hyperparameters are picked by mean validation butterfly RMSE.
SELECT_BY = "butterfly_rmse_bp"


def config(name, data, eps_sq=None, lam=None):
    if name == "plain":
        return {}
    if name == "linear_anneal":
        return {"schedule": "linear"}
    if name == "cyclical_anneal":
        return {"schedule": "cyclical"}
    if name == "uniform_fb":
        return {"floors": np.full(LATENT_DIM, lam)}
    if name == "rate_budgeted":
        return {"floors": rate_floors(data.eigenvalues, eps_sq)}
    if name == "cyclical_rb":
        return {"schedule": "cyclical", "floors": rate_floors(data.eigenvalues, eps_sq)}
    raise ValueError(name)


def run(data, name, seed, **hp):
    torch.set_num_threads(1)
    return train_vae(data.x["train"], seed, **config(name, data, **hp))


def tune_job(job):
    name, key, value, seed = job
    data = Data()
    row = {"method": name, key: value, "seed": seed,
           **evaluate(run(data, name, seed, **{key: value}), data, "val")}
    print(f"tune {name} {key}={value} seed={seed} val butterfly={row[SELECT_BY]:.2f}",
          flush=True)
    return row


def tune(pool, name, key, grid):
    jobs = [(name, key, value, seed) for value in grid for seed in TUNE_SEEDS]
    return pool.submit_all(tune_job, jobs)


def best(table, key):
    return float(table.groupby(key)[SELECT_BY].mean().idxmin())


def final_job(job):
    name, hp, seed = job
    data = Data()
    model = run(data, name, seed, **hp)
    val = evaluate(model, data, "val")
    test = evaluate(model, data, "test")
    # plain Python types only, so the file loads with weights_only=True
    torch.save({"state_dict": model.state_dict(), "method": name, "seed": int(seed),
                "hp": {k: float(v) for k, v in hp.items()}},
               MODELS / f"{name}_seed{seed}.pt")
    print(f"final {name} seed={seed} test butterfly={test['butterfly_rmse_bp']:.2f} "
          f"overall={test['overall_rmse_bp']:.2f} curv_dim={test['curvature_dim']}",
          flush=True)
    return {"method": name, "seed": seed, **hp, **test,
            "val_butterfly_rmse_bp": val["butterfly_rmse_bp"]}


class Pool(ProcessPoolExecutor):
    def submit_all(self, fn, jobs):
        return [self.submit(fn, job) for job in jobs]


def collect(futures):
    return pd.DataFrame([f.result() for f in futures])


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    start = time.time()

    data = Data()
    for split, (a, b) in data.dates.items():
        print(f"{split:5s} {len(data.raw[split])} days  {a} to {b}")
    print("eigenvalues", np.round(data.eigenvalues[:5], 4), flush=True)

    with Pool(max_workers=WORKERS) as pool:
        f1 = tune(pool, "rate_budgeted", "eps_sq", EPS_GRID)
        f2 = tune(pool, "uniform_fb", "lam", LAMBDA_GRID)
        f3 = tune(pool, "cyclical_rb", "eps_sq", EPS_GRID)
        t1, t2, t3 = collect(f1), collect(f2), collect(f3)
        pd.concat([t1, t2, t3]).to_csv(RESULTS / "tuning_validation.csv", index=False)
        eps_rb, lam, eps_hy = best(t1, "eps_sq"), best(t2, "lam"), best(t3, "eps_sq")
        print(f"selected: rate_budgeted eps_sq={eps_rb}, uniform lambda={lam}, "
              f"cyclical_rb eps_sq={eps_hy}", flush=True)

        methods = {
            "plain": {}, "linear_anneal": {}, "cyclical_anneal": {},
            "uniform_fb": {"lam": lam},
            "rate_budgeted": {"eps_sq": eps_rb},
            "cyclical_rb": {"eps_sq": eps_hy},
        }
        jobs = [(name, hp, seed) for name, hp in methods.items() for seed in FINAL_SEEDS]
        rows = collect(pool.submit_all(final_job, jobs))
        rows.to_csv(RESULTS / "test_runs.csv", index=False)

    pca = [{"method": f"PCA-{k}",
            **reconstruction_metrics(data, "test", data.pca_reconstruct("test", k))}
           for k in (2, 3, 4)]
    pd.DataFrame(pca).to_csv(RESULTS / "pca_reference.csv", index=False)

    cols = ["overall_rmse_bp", "butterfly_rmse_bp", "curvature_recon_corr",
            "active_units", "total_kl"]
    summary = rows.groupby("method", sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(RESULTS / "test_summary.csv")
    print(summary.round(3).to_string())
    print(pd.DataFrame(pca).round(3).to_string(index=False))
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
