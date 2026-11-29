"""Write frontend/data.js: model weights plus result tables for the static dashboard."""
import json

import numpy as np
import pandas as pd
import torch

from core import ROOT, LABELS, VAE, Data, kl_per_dim, load_yields, rate_floors
from step1_experiments import RESULTS

DEMO = ROOT / "models" / "demo"
COLS = ["overall_rmse_bp", "butterfly_rmse_bp", "curvature_recon_corr",
        "active_units", "total_kl"]


def rounded(a, d=6):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def load(prefix):
    path = next(DEMO.glob(f"{prefix}_seed*.pt"))
    model = VAE()
    model.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    return model.eval()


def layers(model):
    s = model.state_dict()
    pack = lambda *names: [{"w": rounded(s[n + ".weight"]), "b": rounded(s[n + ".bias"])}
                           for n in names]
    return {"encoder": pack("encoder.0", "encoder.2", "fc_mu"),
            "decoder": pack("decoder.0", "decoder.2", "decoder.4")}


def summarise(frame, method, label):
    f = frame[frame.method == method]
    return {"label": label, **{c: [round(float(f[c].mean()), 3), round(float(f[c].std()), 3)]
                              for c in COLS}}


def main():
    data, frame = Data(), load_yields()
    models = {"ours": load("rate_budgeted"), "plain": load("plain")}
    main_runs = pd.read_csv(RESULTS / "test_runs.csv")
    abl = pd.read_csv(RESULTS / "step2_test_runs.csv")
    curve = pd.read_csv(RESULTS / "rate_curve_runs.csv")
    pca = pd.read_csv(RESULTS / "pca_reference.csv").set_index("method").loc["PCA-3"]

    history, spread, kl = {}, {}, {}
    test = data.raw["test"]
    bfly = lambda c: np.round((2 * c[:, 6] - c[:, 4] - c[:, 8]) * 100, 2).tolist()
    history["dates"] = list(frame.index[data.slices["test"]])
    history["actual"] = bfly(test)
    for key, model in models.items():
        with torch.no_grad():
            mu, logvar = model.encode(data.x["test"])
            history[key] = bfly(data.to_percent(model.decoder(mu).numpy()))
            kl[key] = rounded(np.sort(kl_per_dim(mu, logvar).mean(0).numpy())[::-1], 4)
            spread[key] = rounded(model.encode(data.x["train"])[0].std(0))

    picks = ["2007-01-03", "2009-01-02", "2013-01-02", "2019-08-28", "2020-04-01",
             "2022-01-03", "2023-07-03", "2025-01-02", frame.index[-1]]
    curves = []
    for pick in picks:
        date = frame.index[frame.index >= pick][0]
        curves.append({"date": date, "values": rounded(frame.loc[date].values, 3)})

    out = {
        "labels": LABELS,
        "mean": rounded(data.mean), "scale": rounded(data.scale),
        "models": {k: layers(m) for k, m in models.items()},
        "spread": spread, "klPerDim": kl, "history": history, "curves": curves[::-1],
        "eigenvalues": rounded(data.eigenvalues[:5]),
        "floors": rounded(rate_floors(data.eigenvalues, 0.2)[:5], 3),
        "splits": [{"name": n, "days": len(data.raw[n]), "from": data.dates[n][0],
                    "to": data.dates[n][1], "oneMonth": round(float(data.raw[n][:, 0].mean()), 2)}
                   for n in ("train", "val", "test")],
        "main": [summarise(main_runs, m, label) for m, label in [
            ("plain", "Plain VAE"), ("linear_anneal", "Linear annealing"),
            ("cyclical_anneal", "Cyclical annealing"), ("uniform_fb", "Uniform free bits"),
            ("rate_budgeted", "Rate-budgeted (ours)"), ("cyclical_rb", "Cyclical + rate (ours)")]],
        "pca": {c: round(float(pca[c]), 3) for c in
                ("overall_rmse_bp", "butterfly_rmse_bp")},
        "ablation": [summarise(abl, m, label) for m, label in [
            ("rate_budgeted", "Rate-based split"), ("equal_split_3", "Equal over 3"),
            ("equal_split_16", "Equal over 16")]],
        "rateCurve": {m: g.groupby("value")[["total_kl", "curvature_recon_corr",
                                            "butterfly_rmse_bp", "prior_energy_distance"]]
                      .mean().sort_values("total_kl").round(4).to_dict("list")
                      for m, g in curve.groupby("method")},
    }
    path = ROOT / "frontend" / "data.js"
    path.write_text("window.DATA = " + json.dumps(out, separators=(",", ":")) + ";\n",
                    encoding="utf-8")
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
