#!/usr/bin/env python3
"""Regenerate figures 01-06 (PNG + GIFs) from results/ CSVs.

Maps are centroid bubble maps (no shapefile dependency); AK/HI/DC are
plotted at inset positions.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
META = {'AL': (32.8, -86.8), 'AK': (64.2, -152.5), 'AZ': (34.0, -111.1),
        'AR': (35.2, -91.8), 'CA': (36.8, -119.4), 'CO': (39.1, -105.4),
        'CT': (41.6, -72.7), 'DE': (39.0, -75.5), 'DC': (38.9, -77.0),
        'FL': (27.8, -81.8), 'GA': (33.0, -83.5), 'HI': (19.9, -155.5),
        'ID': (44.2, -114.4), 'IL': (40.3, -89.0), 'IN': (40.3, -86.1),
        'IA': (42.0, -93.2), 'KS': (38.5, -96.7), 'KY': (37.8, -84.3),
        'LA': (31.2, -92.2), 'ME': (45.4, -69.4), 'MD': (39.0, -76.6),
        'MA': (42.4, -71.4), 'MI': (44.3, -84.5), 'MN': (46.4, -94.6),
        'MS': (32.7, -89.7), 'MO': (38.5, -91.8), 'MT': (46.8, -110.4),
        'NE': (41.1, -98.3), 'NV': (38.8, -116.4), 'NH': (43.2, -71.6),
        'NJ': (40.1, -74.5), 'NM': (34.8, -106.2), 'NY': (43.0, -75.5),
        'NC': (35.6, -79.8), 'ND': (47.5, -100.5), 'OH': (40.4, -82.9),
        'OK': (35.0, -97.1), 'OR': (43.8, -120.6), 'PA': (41.2, -77.2),
        'RI': (41.6, -71.5), 'SC': (34.0, -81.0), 'SD': (43.9, -99.9),
        'TN': (35.5, -86.6), 'TX': (31.1, -97.6), 'UT': (39.3, -111.1),
        'VT': (44.6, -72.6), 'VA': (37.8, -78.2), 'WA': (47.4, -120.7),
        'WV': (38.5, -80.5), 'WI': (43.8, -88.8), 'WY': (43.1, -107.6)}
# inset positions for map display (lon, lat)
POS = {s: (lon, lat) for s, (lat, lon) in META.items()}
POS.update({'AK': (-125, 27), 'HI': (-112, 25), 'DC': (-74.5, 36.5),
            'PR': (-100, 25)})

summ = json.load(open(f"{OUT}/summary.json"))
through = pd.Timestamp(summ["data_through"]).strftime("%b %Y")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, name), bbox_inches="tight")
    plt.close(fig)
    print(name)


# ---- 01 national ITS ----
fit = pd.read_csv(f"{OUT}/national_fit_gen_gwh.csv", parse_dates=["Date"])
g = summ["national_gen_gwh"]
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
ax = axes[0]
ax.plot(fit.Date, fit.gen_gwh / 1000, lw=1, alpha=.6, label="Actual generation")
ax.plot(fit.Date, fit.fitted / 1000, lw=2, label="ITS fitted")
ax.plot(fit.Date, fit.counterfactual / 1000, lw=2, ls="--",
        label="Counterfactual (pre-2023 trend)")
ax.axvline(pd.Timestamp("2023-03-01"), color="r", ls=":", label="Mar 2023")
ax.set_ylabel("TWh / month")
ax.set_title(f"U.S. electricity generation: post-Mar-2023 structural shift "
             f"(data through {through})\n"
             f"trend change β₃ = +{g['b3']:.0f} GWh/mo² "
             f"(HAC SE {g['b3_se_hac6']:.0f}, p<0.001), R²={g['r2']:.3f}")
ax.legend(ncol=2, fontsize=9)
ax = axes[1]
excess = (fit.fitted - fit.counterfactual) / 1000
ax.fill_between(fit.Date, excess, color="tab:orange", alpha=.7)
ax.axvline(pd.Timestamp("2023-03-01"), color="r", ls=":")
ax.set_ylabel("Excess TWh/mo")
ax.set_title(f"Cumulative excess Mar 2023–{through}: "
             f"{g['cum_excess_gwh']/1000:.0f} TWh "
             f"({g['cum_excess_gwh']/g['post_total']*100:.1f}% of post-period "
             f"generation)", fontsize=10)
save(fig, "01_national_its.png")

# ---- 02 top-15 states ----
st = pd.read_csv(f"{OUT}/state_its.csv").head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 7))
colors = ["tab:blue" if q < .05 else "grey" for q in st.q_hac6]
ax.barh(st.state, st.b3, xerr=1.96 * st.b3_se_hac6, color=colors,
        error_kw={"capsize": 3})
ax.set_xlabel("Trend change β₃ in retail sales (GWh/mo²), 95% HAC CI")
ax.set_title(f"State demand acceleration after Mar 2023 (top 15 of 51; "
             f"through {through})\nblue = BH-significant (q<0.05); "
             f"{summ['state_counts']['sig_pos_bh_hac6']}/51 states BH-significant")
save(fig, "02_top15_states.png")

# ---- 03 generation gap ----
gp = pd.read_csv(f"{OUT}/state_gap.csv")
sel = pd.concat([gp.head(12), gp.tail(12)])
fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(sel.state, sel.gap / 1000,
        color=["tab:red" if v < 0 else "tab:green" for v in sel.gap])
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("Mean generation − retail sales, last 12 months (TWh/mo)")
ax.set_title(f"Generation–sales gap by state (12 largest deficits & surpluses; "
             f"through {through})")
save(fig, "03_generation_gap.png")

# ---- 04 game theory ----
gm = pd.read_csv(f"{OUT}/scheduling_game.csv")
shap = summ["shapley"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
x = np.arange(len(gm))
axes[0].bar(x - .2, gm.ew_legacy, .4, label="Legacy")
axes[0].bar(x + .2, gm.ew_sds, .4, label="Software-defined scheduling")
axes[0].set_xticks(x, gm.state)
axes[0].set_title("Expected welfare (illustrative units)")
axes[0].legend(fontsize=8)
axes[1].bar(gm.state, gm.dividend, color="tab:purple")
axes[1].set_title("SDS dividend\n(off-equilibrium / worst-case gain)")
alloc = shap["allocations"]
axes[2].bar(list(alloc), [alloc[k] for k in alloc], color="teal")
axes[2].set_ylabel("\\$M / month")
axes[2].set_title(f"Shapley allocation of transfer welfare\n"
                  f"v(grand) = \\${shap['v_grand']:.0f}M/mo")
fig.suptitle(f"Scheduling game, SDS dividend, Shapley allocation "
             f"(through {through})")
save(fig, "04_game_theory.png")


# ---- maps ----
def bubble_map(values, title, cmap="RdYlGn_r", vmin=None, vmax=None,
               labels=True, figsize=(12, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    states = [s for s in values.index if s in POS]
    xs = [POS[s][0] for s in states]
    ys = [POS[s][1] for s in states]
    vals = values[states].values.astype(float)
    sc = ax.scatter(xs, ys, s=320, c=vals, cmap=cmap, vmin=vmin, vmax=vmax,
                    edgecolors="k", linewidths=.5)
    if labels:
        for s, x0, y0 in zip(states, xs, ys):
            ax.text(x0, y0, s, ha="center", va="center", fontsize=7,
                    fontweight="bold")
    ax.set_xlim(-130, -65)
    ax.set_ylim(23, 51)
    ax.set_aspect(1.25)
    ax.axis("off")
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, shrink=.7)
    return fig


st_all = pd.read_csv(f"{OUT}/state_its.csv").set_index("state")
fig = bubble_map(st_all.pct_growth,
                 f"AI-era demand growth by state: β₃ × post months / "
                 f"pre-2023 mean sales (%)\nthrough {through}")
save(fig, "05_ai_delta_map_static.png")

# animated: model-implied monthly excess sales (GWh) by year-end
frames = []
shock = pd.Timestamp("2023-03-01")
for yr in range(2023, 2027):
    date = min(pd.Timestamp(f"{yr}-12-01"),
               pd.Timestamp(summ["data_through"]))
    tp = max((date - shock).days / 30.44, 0)
    excess = st_all.b2 + st_all.b3 * tp
    fig = bubble_map(excess.clip(lower=0),
                     f"Model-implied excess retail sales (GWh/mo), "
                     f"{date.strftime('%b %Y')}",
                     vmin=0, vmax=float((st_all.b2 + st_all.b3 *
                                          ((pd.Timestamp(summ['data_through']) - shock).days / 30.44)).clip(lower=0).max()))
    path = f"/tmp/frame_delta_{yr}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    frames.append(Image.open(path).convert("RGB"))
frames[0].save(os.path.join(ROOT, "05_ai_delta_map.gif"), save_all=True,
               append_images=frames[1:], duration=900, loop=0)
print("05_ai_delta_map.gif")

# ---- 06 transfers ----
tr = pd.read_csv(f"{OUT}/transfers_recalibrated.csv") \
    .sort_values("welfare_musd", ascending=False)
t = summ["transfers_recalibrated"]


def transfer_map(routes, title):
    fig, ax = plt.subplots(figsize=(12, 7))
    gap = gp.set_index("state").gap
    states = [s for s in gap.index if s in POS]
    ax.scatter([POS[s][0] for s in states], [POS[s][1] for s in states],
               s=300, c=gap[states] / 1000, cmap="RdYlGn", vmin=-4, vmax=4,
               edgecolors="k", linewidths=.5)
    for s in states:
        ax.text(POS[s][0], POS[s][1], s, ha="center", va="center",
                fontsize=7, fontweight="bold")
    for r in routes.itertuples():
        x0, y0 = POS[r.exporter]
        x1, y1 = POS[r.importer]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="navy", alpha=.65,
                                    lw=max(.6, r.vol_gwh / 450),
                                    connectionstyle="arc3,rad=0.15"))
    ax.set_xlim(-130, -65)
    ax.set_ylim(23, 51)
    ax.set_aspect(1.25)
    ax.axis("off")
    ax.set_title(title)
    return fig


fig = transfer_map(
    tr, f"Nash-bargained interstate transfers (recalibrated avoided cost)\n"
        f"{t['routes']} routes, {t['vol']:,.0f} GWh/mo, prices "
        f"\\${t['price_min']:.0f}–{t['price_max']:.0f}/MWh, welfare "
        f"\\${t['welfare_musd']:.0f}M/mo; through {through}\n"
        f"bubble color = generation–sales gap (TWh/mo); "
        f"no transmission constraints modeled")
save(fig, "06_power_transfer_static.png")

frames = []
for i in range(1, len(tr) + 1):
    fig = transfer_map(tr.head(i),
                       f"Transfer routes by welfare rank ({i}/{len(tr)})")
    path = f"/tmp/frame_tr_{i}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    frames.append(Image.open(path).convert("RGB"))
frames[0].save(os.path.join(ROOT, "06_power_transfer_flow.gif"), save_all=True,
               append_images=frames[1:], duration=600, loop=0)
print("06_power_transfer_flow.gif")
print("DONE figures")
