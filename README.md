# ai-ate-the-grid

## When AI Ate the Grid: A Game-Theoretic Autopsy of America's Post-AI Power Crisis

This project analyzes how AI infrastructure (LLM training clusters, GPU data centers) is reshaping U.S. electricity demand and proposes game-theoretic solutions for grid scheduling, power transfer, and optimal facility placement.

**Latest update (Dec 2026): data extended through September 2026 (year-to-date), full pipeline re-run with hardened inference.** Headline numbers below are from the canonical `scripts/` pipeline; machine-readable results are in `results/summary.json`.

---

## Key findings (data through Sep 2026)

- **National structural shift.** U.S. generation was on a flat pre-trend (+30 GWh/mo, p=0.64) before March 2023. After March 2023 the trend accelerates by **β₃ = +746 GWh/mo²** (OLS 95% CI [500, 992]; Newey–West HAC SE 107, p<0.001; R²=0.957; 105 months, Jan 2018–Sep 2026). The level shift (+3,013 GWh, p=0.39) is not significant — this is a slope break, not a jump.
- **Cumulative excess: 804 TWh** (Mar 2023–Sep 2026, 43 months; HAC SE 234 TWh), 5.1% of post-period generation. By Sep 2026 the model-implied excess is **34.4 TWh/month**. Retail sales show the same break (β₃ = +606 GWh/mo², cumulative excess 585 TWh).
- **States.** **37 of 51** jurisdictions have significantly accelerating retail-sales trends after Benjamini–Hochberg correction with HAC errors (39/51 unadjusted OLS; 25/51 Bonferroni). Largest trend changes: **Ohio +60.2, Texas +39.8 (n.s. after correction), Indiana +36.2, Georgia +31.8, Tennessee +27.0, Illinois +25.4, North Carolina +24.0, Virginia +22.2** GWh/mo². Ohio's implied growth is +21.0% of its pre-2023 mean sales, Indiana +18.6%, Tennessee +14.0%.
- **Generation–sales gap** (last 12 months): 20 deficit / 31 surplus states. Largest net importers: **California −3,908, Virginia −3,875, Massachusetts −2,683, Tennessee −2,098, Maryland −1,660 GWh/mo**. Largest surpluses: Pennsylvania +8,413, Texas +7,292, Illinois +5,141 GWh/mo. Virginia's gap has widened by −1,159 GWh/mo vs pre-2023; California's has improved (+1,621).
- **Scheduling game.** Software-defined scheduling (SDS) raises expected welfare in all 10 stressed states modeled (largest gain: Ohio) and improves worst-case payoffs. Honest caveat: the pure-strategy Nash equilibrium is (Load-Shift, Curtail) in **both** legacy and SDS regimes — SDS is insurance/robustness value, not an equilibrium change. Payoff units are illustrative, not calibrated to market data.
- **Interstate transfers.** Nash-bargained routing with a recalibrated, capped avoided-cost function: **14 routes, 9,463 GWh/mo, prices $52–83/MWh (volume-weighted $72), welfare ≈ $877M/month**. Sensitivity: avoided-cost cap $100/MWh → $613M/mo; cap $180 → $1,230M/mo. No transmission/interface constraints are modeled — long routes (e.g. TX→CA) are not physically screened.
- **Shapley allocation** of transfer welfare among top-5 surplus exporters (v(grand) = $878M/mo): PA $266M, TX $231M, IL $164M, AL $142M, MS $75M per month.
- **Siting.** Headroom-aware score ranks **Illinois, Alabama, Pennsylvania, Montana, Texas** at the top; Virginia ranks 38th of 51 — current data-center concentration in Virginia is sub-optimal on headroom grounds.

### Identification caveat (placebos)

Interrupted time series alone cannot cleanly date the break to March 2023: placebo interventions in the pre-2023 sample also produce significant trend changes (Mar 2021: +695, HAC p=0.005; Mar 2022: −1,561, HAC p=0.001; both survive excluding COVID months), reflecting an unstable pre-period (COVID collapse/rebound, 2021–22 weather/industrial swings). We therefore frame the result as a **post-AI-shock structural shift**, not proof that AI caused the entire increment. Robustness: log spec, COVID-excluded (+745), sample-from-2019 (+563), and alternative intervention dates (Nov 2022 / Jun 2023 / Jan 2024: +748 / +752 / +706) all retain a significant positive β₃.

---

## Quick start (canonical pipeline)

No API key needed — the pipeline uses EIA's keyless bulk files (the same EIA-923 generation / EIA-861M sales data the API serves).

```bash
pip install numpy pandas matplotlib scipy pillow

python3 scripts/load_eia_bulk.py   # download EIA bulk files -> results/*_tidy.csv
python3 scripts/run_analysis.py    # ITS + games + transfers + Shapley + siting -> results/
python3 scripts/make_figures.py    # regenerate figures 01-06 (PNG + GIF)
```

`PostAI-PowerGrid-NashEquli.ipynb` is the original exploratory notebook and is **illustrative**; `scripts/` is canonical. If you run the notebook against the live EIA API, supply your own free key (https://www.eia.gov/opendata/register.php) via environment variable — never hardcode it:

```bash
export EIA_API_KEY=your_key_here
```

---

## What this does

| # | Analysis | Method |
|---|----------|--------|
| 1 | Structural demand shift at national level post-March 2023 | Interrupted Time Series, Newey–West HAC SEs |
| 2 | Ranks all 51 states by demand acceleration | Per-state ITS, BH/Bonferroni correction |
| 3 | Generation vs consumption gap (surplus/deficit states) | Supply–demand decomposition |
| 4 | Optimal AI workload scheduling per region | 2×2 Nash equilibrium (pure strategies) |
| 5 | Power routing from surplus to deficit states | Cooperative game + Nash bargaining |
| 6 | Fair split of transfer welfare among exporters | Shapley value (exact, 32 coalitions) |
| 7 | Scores states for optimal new data center siting | Multi-criteria (headroom, growth, capacity, dividend) |
| 8 | Animated maps of excess demand and transfer routes | Model-implied, from ITS/game outputs |

## Mathematical methods

### Interrupted Time Series

```
Y_t = β₀ + β₁·T + β₂·D_t + β₃·(T − T₀)·D_t + Σγ_m·1[month=m] + ε_t
```

- `β₂` = level shift at March 2023; `β₃` = trend change (acceleration per month)
- Counterfactual: `Y_t` with `D_t = 0`
- National outcome = generation; state outcome = retail sales
- Inference: Newey–West HAC (lag 6; lags 3/12 national), BH + Bonferroni across 51 states, placebo dates reported

### Scheduling game

2-player game: **Data Center Operator** (Full Compute / Load Shift) vs **Utility Grid Provider** (Peak Pricing / Curtailment), parameterized by state stress `max(1, 1 + β₃/20)` and headroom (mean generation / mean sales, last 6 months). Software-defined scheduling modifies off-equilibrium payoffs; see caveat above.

### Nash bargaining (transfer pricing)

```
p* = (MC_exporter + AC_importer) / 2
MC = 25 + 1000/(gap + 50)                     ($/MWh)
AC = min(140, 60 + 0.025·|gap|)               ($/MWh, recalibrated & capped)
```

The original notebook's avoided-cost function implied >$1,100/MWh for Virginia; the recalibrated cap reflects avoided retail+capacity cost (US average retail ≈ $135/MWh, industrial ≈ $85, wholesale hubs ≈ $25–55). Original-spec results are kept in `results/transfers_original.csv` for comparison.

### Shapley value

```
φᵢ(v) = Σ [|S|!(|N|−|S|−1)! / |N|!] · [v(S∪{i}) − v(S)]
```

Coalition = top-5 surplus exporters; `v(S)` = greedy max welfare matching S supply to top-10 deficit needs at recalibrated prices.

### Siting score

`Score = 0.35·H + 0.20·G + 0.25·Cap + 0.20·N` (headroom, low-growth, capacity, SDS dividend). Known weaknesses: Cap saturates at 100 for nearly all states; N defaults to 50 outside the top-10 game states.

---

## Output files

| File | Description |
|------|-------------|
| `01_national_its.png` | National ITS fit, counterfactual, cumulative excess |
| `02_top15_states.png` | Top-15 state trend changes with HAC CIs |
| `03_generation_gap.png` | Largest deficit/surplus states |
| `04_game_theory.png` | Scheduling welfare, SDS dividend, Shapley allocation |
| `05_ai_delta_map_static.png` / `.gif` | State demand growth / animated excess sales |
| `06_power_transfer_static.png` / `_flow.gif` | Transfer routes on gap map / animated by rank |
| `results/summary.json` | All headline numbers, machine-readable |
| `results/*.csv` | Tidy data, state ITS, gaps, games, transfers, siting |
| `scripts/` | Canonical pipeline (load → analyze → figures) |
| `PostAI-PowerGrid-NashEquli.ipynb` | Original exploratory notebook (illustrative) |

## Data source

**U.S. Energy Information Administration (EIA)** keyless bulk files, downloaded Dec 2026:

- Generation: EIA-923 state monthly generation — https://www.eia.gov/electricity/data/state/generation_monthly.xlsx
- Sales: EIA-861M retail sales by state/sector — https://www.eia.gov/electricity/data/eia861m/xls/sales_revenue.xlsx
- Range: **January 2018 – September 2026** (105 months, 51 jurisdictions; latest published at download)
- Raw files are not committed (`data/raw/` is gitignored); `scripts/load_eia_bulk.py` re-downloads them and prints SHA-256 hashes.

## Requirements

- Python 3.8+
- numpy, pandas, matplotlib, scipy, pillow

## License

Analysis and code provided for research and educational purposes. EIA data is public domain (U.S. government work).
