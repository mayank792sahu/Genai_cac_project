# Rate-Budgeted Free Bits for Yield-Curve Stress Testing

MDS510A Applied Generative AI, CAC project.

A VAE trained on US Treasury yield curves tends to suffer posterior collapse and lose
curvature, a low-variance but economically meaningful factor. This project gives each latent
dimension its own free-bits allowance, set from principal-component variances:

    lambda_i = 1/2 * ln(1 + v_i / eps^2)
    loss     = reconstruction + sum_i max(lambda_i, KL_i)

![Dashboard overview](results/screenshots/shot_overview.png)

## Results (test data 2022-2026, 10 seeds)

| Method | Overall RMSE (bp) | Butterfly RMSE (bp) | Curvature corr. | KL (nats) |
|---|---|---|---|---|
| Plain VAE | 46.3 | 21.0 | 0.32 | 2.8 |
| Cyclical annealing | 46.3 | 20.9 | 0.31 | 2.8 |
| Uniform free bits (0.5) | 48.8 | 17.4 | 0.73 | 10.1 |
| **Rate-budgeted (eps^2 = 0.2)** | **34.5** | **19.0** | **0.71** | **4.4** |
| PCA, 3 components | 11.7 | 18.1 | by construction | - |

- At the same floor budget, the rate-based split recovers about twice the curvature of an
  equal split (0.58 against 0.29-0.32, at eps^2 = 0.4).
- It is not best on every measure: uniform free bits with a large floor, or a beta-VAE with a
  very small beta, can reconstruct better while using more latent information.

![Comparison at different KL rates](results/figures/rate_curve.png)

## Dashboard

![Stress testing](results/screenshots/shot_stress.png)

![Butterfly spread on unseen days](results/screenshots/shot_history.png)

Neither model follows the full size of the butterfly swings, and the stress tester is a
course demonstration, not a risk model.

## Run the demo

Web dashboard: open `frontend/index.html` in a browser (the trained models run in the page;
an internet connection is needed for the chart library).

Streamlit version:

    pip install -r requirements.txt
    streamlit run app.py

## Reproduce the results

Run from the `src` folder:

    python step1_experiments.py   # tune on validation, 10-seed test results
    python step2_ablations.py     # wider search, beta-VAE, equal-budget ablations
    python step3_rate_curve.py    # comparison at different KL rates
    python export_dashboard.py    # data for the web dashboard

The scripts use 8 parallel processes; lower `WORKERS` on a smaller machine. Small numerical
differences are expected across machines.

## Layout

    app.py            Streamlit stress tester
    src/              model, training, evaluation and experiment scripts
    data/             cached FRED yields
    results/          result tables and figures
    models/demo/      the two models used by the app and dashboard
    frontend/         web dashboard

## Data

Daily US Treasury constant-maturity yields from FRED, Federal Reserve Bank of St. Louis
(series DGS1MO to DGS30), 2006 to 2026.
