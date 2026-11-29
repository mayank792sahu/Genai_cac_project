"""Yield-curve stress tester.  Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from core import I2Y, I5Y, I10Y, LABELS, VAE, Data, load_yields  # noqa: E402

DEMO = Path(__file__).parent / "models" / "demo"
BLUE, GREY, INK = "#0071e3", "#a1a1a6", "#1d1d1f"
SCENARIOS = {  # level, slope, curvature in basis points
    "Rates up 100 bp": (100, 0, 0),
    "Rates down 100 bp": (-100, 0, 0),
    "Steepener": (0, 100, 0),
    "Flattener": (0, -100, 0),
    "Belly up (butterfly)": (0, 0, 50),
    "Belly down (butterfly)": (0, 0, -50),
    "Custom": (0, 0, 0),
}
# position of each maturity between the short (0) and long (1) end, on a log scale
YEARS = np.array([1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
POS = np.log(YEARS / YEARS[0]) / np.log(YEARS[-1] / YEARS[0])
HUMP = np.exp(-((np.log(YEARS) - np.log(5)) ** 2) / (2 * 0.7 ** 2))


@st.cache_resource
def get_data():
    return Data(), load_yields()


@st.cache_resource
def get_model(prefix):
    path = next(DEMO.glob(f"{prefix}_seed*.pt"))
    model = VAE()
    model.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    return model.eval()


def to_x(data, curve):
    return torch.tensor((curve - data.mean) / data.scale, dtype=torch.float32)[None]


@st.cache_data
def closest_shock(prefix, base, target):
    """Latent move whose decoded *change* best matches the requested shock (in percent)."""
    data, _ = get_data()
    model = get_model(prefix)
    scale = torch.tensor(data.scale, dtype=torch.float32)
    goal = torch.tensor(np.array(target), dtype=torch.float32)
    torch.manual_seed(0)
    with torch.no_grad():
        z0, _ = model.encode(to_x(data, np.array(base)))
        start = model.decoder(z0)
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.05)
    for _ in range(400):
        change = (model.decoder(z0 + delta) - start) * scale
        loss = (change - goal).pow(2).mean() + 1e-3 * delta.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        change = (model.decoder(z0 + delta) - start) * scale
    return change[0].numpy(), float(delta.detach().norm())


def butterfly_bp(c):
    return (2 * c[I5Y] - c[I2Y] - c[I10Y]) * 100


def plot(lines, title):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for label, curve, colour, style in lines:
        ax.plot(LABELS, curve, style, color=colour, label=label, linewidth=2)
    ax.set_title(title, color=INK, loc="left")
    ax.set_ylabel("Yield (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    st.pyplot(fig)
    plt.close(fig)


st.set_page_config(page_title="Yield Curve Stress Tester", layout="wide")
data, frame = get_data()

st.title("Yield Curve Stress Tester")
st.caption("A VAE with rate-budgeted free bits, compared with a plain VAE. "
           "A course demonstration, not a risk model.")

dates = list(frame.index)
date = st.sidebar.selectbox("Starting curve (date)", dates[::-1])
base = frame.loc[date].values.astype(float)

stress_tab, latent_tab = st.tabs(["Stress scenarios", "Latent explorer"])

with stress_tab:
    name = st.radio("Scenario", list(SCENARIOS), horizontal=True)
    level, slope, curv = SCENARIOS[name]
    if name == "Custom":
        c1, c2, c3 = st.columns(3)
        level = c1.slider("Level (bp)", -200, 200, 0, 10)
        slope = c2.slider("Slope: long minus short (bp)", -200, 200, 0, 10)
        curv = c3.slider("Curvature: 5-year hump (bp)", -100, 100, 0, 5)
    target = (level + slope * (POS - 0.5) + curv * HUMP) / 100

    ours, _ = closest_shock("rate_budgeted", tuple(base), tuple(target))
    plain, _ = closest_shock("plain", tuple(base), tuple(target))
    plot([("Starting curve", base, GREY, "--"),
          ("Requested shock", base + target, INK, ":"),
          ("Rate-budgeted VAE", base + ours, BLUE, "-o"),
          ("Plain VAE", base + plain, "#ff9500", "-s")], name)

    st.dataframe(pd.DataFrame({
        "": ["Requested", "Rate-budgeted VAE", "Plain VAE"],
        "Miss from requested shock (RMSE, bp)": [
            round(float(np.sqrt(np.mean((m - target) ** 2)) * 100), 1)
            for m in (target, ours, plain)],
        "10Y change (bp)": [round(float(m[I10Y] * 100)) for m in (target, ours, plain)],
        "2s10s change (bp)": [round(float((m[I10Y] - m[I2Y]) * 100))
                              for m in (target, ours, plain)],
        "Butterfly change (bp)": [round(float(butterfly_bp(m)))
                                  for m in (target, ours, plain)],
    }), hide_index=True, use_container_width=True)
    st.caption("Each model searches its latent space for the move that best reproduces the "
               "requested shock. A large miss means the model cannot express that shape.")

with latent_tab:
    st.write("The four most active latent dimensions of the rate-budgeted model. "
             "Dimensions usually mix level, slope and curvature, so read the effect from "
             "the chart rather than from a factor name.")
    model = get_model("rate_budgeted")
    with torch.no_grad():
        spread = model.encode(data.x["train"])[0].std(0)
        z0, _ = model.encode(to_x(data, base))
    z = z0.clone()
    for col, dim in zip(st.columns(4), torch.argsort(spread, descending=True)[:4].tolist()):
        step = col.slider(f"Dimension {dim} (σ)", -3.0, 3.0, 0.0, 0.25)
        z[0, dim] += step * float(spread[dim])
    with torch.no_grad():
        change = (model.decoder(z) - model.decoder(z0))[0].numpy() * data.scale
    plot([("Starting curve", base, GREY, "--"),
          ("After latent move", base + change, BLUE, "-o")], "Model-implied change")
    a, b, c = st.columns(3)
    a.metric("10Y change", f"{change[I10Y] * 100:+.0f} bp")
    b.metric("2s10s change", f"{(change[I10Y] - change[I2Y]) * 100:+.0f} bp")
    c.metric("Butterfly change", f"{butterfly_bp(change):+.0f} bp")
