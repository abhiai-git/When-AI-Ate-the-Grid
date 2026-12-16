#!/usr/bin/env python3
"""Full analysis pipeline: ITS (national + 51 states), generation-sales gap,
scheduling game, Nash-bargaining transfers, Shapley allocation, siting score.

Inference hardening vs the original notebook:
  - Newey-West HAC standard errors (lags 3/6/12 national, lag 6 states)
  - Benjamini-Hochberg + Bonferroni multiple-testing adjustment (states)
  - Placebo intervention dates and robustness specs (reported, incl. failures)
  - Transfer avoided-cost recalibrated/capped at plausible $/MWh levels

Reads results/generation_tidy.csv + results/sales_tidy.csv
(written by scripts/load_eia_bulk.py). Writes CSV/JSON to results/.
"""
import itertools
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
SHOCK = pd.Timestamp("2023-03-01")
STATES = ['AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'DC', 'FL', 'GA',
          'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD', 'MA',
          'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ', 'NM', 'NY',
          'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 'SD', 'TN', 'TX',
          'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY']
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


# ---------- OLS with HAC (Newey-West) ----------
class OLS:
    def __init__(self, X, y, names):
        self.names, self.X, self.y = names, X, y
        self.n, self.k = X.shape
        self.xtx_inv = np.linalg.inv(X.T @ X)
        self.beta = self.xtx_inv @ X.T @ y
        self.resid = y - X @ self.beta
        s2 = (self.resid @ self.resid) / (self.n - self.k)
        self.cov_ols = s2 * self.xtx_inv
        self.r2 = 1 - (self.resid @ self.resid) / ((y - y.mean()) @ (y - y.mean()))

    def cov_hac(self, lags):
        X, e = self.X, self.resid
        S = np.zeros((self.k, self.k))
        for lag in range(lags + 1):
            w = 1 - lag / (lags + 1)
            G = (X[lag:] * e[lag:, None]).T @ (X[:self.n - lag] * e[:self.n - lag, None]) \
                if lag else (X * e[:, None]).T @ (X * e[:, None])
            S += w * (G if lag == 0 else G + G.T)
        return self.xtx_inv @ S @ self.xtx_inv

    def se_p(self, cov):
        se = np.sqrt(np.diag(cov))
        t = self.beta / se
        p = 2 * stats.t.sf(np.abs(t), self.n - self.k)
        return se, p

    def idx(self, name):
        return self.names.index(name)


def design(df, shock=SHOCK):
    d = df.copy().reset_index(drop=True)
    d["Time"] = np.arange(len(d))
    d["Post"] = (d.Date >= shock).astype(int)
    d["TimePost"] = [(x - shock).days / 30.44 if x >= shock else 0.0
                     for x in d.Date]
    months = pd.get_dummies(d.Date.dt.month, prefix="m", drop_first=True,
                            dtype=float)
    X = np.column_stack([np.ones(len(d)), d.Time, d.Post, d.TimePost,
                         months.values])
    names = ["const", "Time", "Post", "TimePost"] + list(months.columns)
    return d, X, names


def its(df, y, shock=SHOCK):
    d, X, names = design(df, shock)
    return d, OLS(X, d[y].values.astype(float), names)


def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    q = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1.0)
    return out


# ---------- load ----------
gen = pd.read_csv(f"{OUT}/generation_tidy.csv", parse_dates=["Date"])
sales = pd.read_csv(f"{OUT}/sales_tidy.csv", parse_dates=["Date"])
nat_gen = gen[gen.STATE == "US-Total"][["Date", "gen_gwh"]].reset_index(drop=True)
nat_sales = sales.groupby("Date", as_index=False)["sales_gwh"].sum()
nat = nat_gen.merge(nat_sales, on="Date").reset_index(drop=True)
nat.to_csv(f"{OUT}/national.csv", index=False)
print("national months", len(nat), nat.Date.min().date(), nat.Date.max().date())
state_data = {}
for sid in STATES:
    df = sales[sales.STATE == sid][["Date", "sales_gwh"]].merge(
        gen[gen.STATE == sid][["Date", "gen_gwh"]], on="Date", how="left")
    state_data[sid] = df.sort_values("Date").reset_index(drop=True)

res = {"data_through": str(nat.Date.max().date()), "n_months": len(nat)}

# ---------- national ITS ----------
for y in ["gen_gwh", "sales_gwh"]:
    d, m = its(nat, y)
    se_ols, p_ols = m.se_p(m.cov_ols)
    i3, i2 = m.idx("TimePost"), m.idx("Post")
    post = d[d.Date >= SHOCK]
    grad = np.zeros(m.k)
    grad[i2] = len(post)
    grad[i3] = post["TimePost"].sum()
    out = dict(n=m.n, r2=m.r2, b1=m.beta[m.idx("Time")],
               b1_p=p_ols[m.idx("Time")], b2=m.beta[i2], b2_se=se_ols[i2],
               b2_p=p_ols[i2], b3=m.beta[i3], b3_se=se_ols[i3], b3_p=p_ols[i3],
               b3_ci_lo=m.beta[i3] - 1.96 * se_ols[i3],
               b3_ci_hi=m.beta[i3] + 1.96 * se_ols[i3],
               dw=float(np.sum(np.diff(m.resid) ** 2) / np.sum(m.resid ** 2)),
               cum_excess_gwh=float(grad @ m.beta), post_months=len(post),
               final_month_excess=float(m.beta[i2] + m.beta[i3] * post["TimePost"].iloc[-1]),
               post_total=float(post[y].sum()),
               cum_se_ols=float(math.sqrt(grad @ m.cov_ols @ grad)))
    for L in (3, 6, 12):
        cov = m.cov_hac(L)
        se, p = m.se_p(cov)
        out[f"b3_se_hac{L}"], out[f"b3_p_hac{L}"] = se[i3], p[i3]
        out[f"b2_p_hac{L}"] = p[i2]
        out[f"cum_se_hac{L}"] = float(math.sqrt(grad @ cov @ grad))
    # fitted + counterfactual for figures
    d2 = d.copy()
    d2["fitted"] = m.X @ m.beta
    Xcf = m.X.copy()
    Xcf[:, i2] = 0
    Xcf[:, i3] = 0
    d2["counterfactual"] = Xcf @ m.beta
    d2[["Date", y, "fitted", "counterfactual"]].to_csv(
        f"{OUT}/national_fit_{y}.csv", index=False)
    res[f"national_{y}"] = out
    print(y, {k: round(v, 4) if isinstance(v, float) else v
              for k, v in out.items()})

# ---------- placebo / alt dates / robustness ----------
alt = []
for label, shock, sample in [
        ("placebo 2021-03 (pre-2023 sample)", "2021-03-01", "pre"),
        ("placebo 2022-03 (pre-2023 sample)", "2022-03-01", "pre"),
        ("placebo 2021-03 (full sample)", "2021-03-01", "full"),
        ("alt 2022-11", "2022-11-01", "full"),
        ("alt 2023-06", "2023-06-01", "full"),
        ("alt 2024-01", "2024-01-01", "full")]:
    df = nat[nat.Date < SHOCK] if sample == "pre" else nat
    d, m = its(df.reset_index(drop=True), "gen_gwh", pd.Timestamp(shock))
    se_h, p_h = m.se_p(m.cov_hac(6))
    _, p_o = m.se_p(m.cov_ols)
    i3 = m.idx("TimePost")
    alt.append(dict(spec=label, n=m.n, b3=m.beta[i3], p_ols=p_o[i3],
                    p_hac6=p_h[i3]))
    print(alt[-1])
res["alt_dates"] = alt

robust = []
nat2 = nat.copy()
nat2["log_gen"] = np.log(nat2.gen_gwh)
for label, df, y in [
        ("log generation", nat2, "log_gen"),
        ("exclude COVID Mar2020-Feb2021",
         nat2[~((nat2.Date >= "2020-03-01") & (nat2.Date <= "2021-02-01"))],
         "gen_gwh"),
        ("sample from 2019", nat2[nat2.Date >= "2019-01-01"], "gen_gwh")]:
    d, m = its(df.reset_index(drop=True), y)
    _, p_h = m.se_p(m.cov_hac(6))
    _, p_o = m.se_p(m.cov_ols)
    i3 = m.idx("TimePost")
    robust.append(dict(spec=label, n=m.n, b3=m.beta[i3], p_ols=p_o[i3],
                       p_hac6=p_h[i3]))
    print(robust[-1])
pre = nat[(nat.Date < SHOCK) &
          ~((nat.Date >= "2020-03-01") & (nat.Date <= "2021-02-01"))]
for shock in ["2021-03-01", "2022-03-01"]:
    d, m = its(pre.reset_index(drop=True), "gen_gwh", pd.Timestamp(shock))
    _, p_h = m.se_p(m.cov_hac(6))
    _, p_o = m.se_p(m.cov_ols)
    i3 = m.idx("TimePost")
    robust.append(dict(spec=f"placebo {shock} pre-sample ex-COVID", n=m.n,
                       b3=m.beta[i3], p_ols=p_o[i3], p_hac6=p_h[i3]))
    print(robust[-1])
res["robust"] = robust

# ---------- state ITS (retail sales) + BH ----------
rows = []
for sid, df in state_data.items():
    d, m = its(df, "sales_gwh")
    se_o, p_o = m.se_p(m.cov_ols)
    se_h, p_h = m.se_p(m.cov_hac(6))
    i3 = m.idx("TimePost")
    pre_avg = d.loc[d.Date < SHOCK, "sales_gwh"].mean()
    months_post = int(d.Post.sum())
    rec = d.tail(6)
    rows.append(dict(state=sid, n=m.n, b1=m.beta[m.idx("Time")],
                     b2=m.beta[m.idx("Post")], b3=m.beta[i3],
                     b3_se=se_o[i3], p_ols=p_o[i3], b3_se_hac6=se_h[i3],
                     p_hac6=p_h[i3], r2=m.r2, pre_avg=pre_avg,
                     months_post=months_post,
                     pct_growth=m.beta[i3] * months_post / pre_avg * 100,
                     headroom=rec.gen_gwh.mean() / rec.sales_gwh.mean(),
                     rec_gen=rec.gen_gwh.mean(), rec_sales=rec.sales_gwh.mean()))
st = pd.DataFrame(rows)
st["q_ols"] = bh(st.p_ols)
st["q_hac6"] = bh(st.p_hac6)
st["bonf_ols"] = np.minimum(st.p_ols * len(st), 1.0)
st["bonf_hac6"] = np.minimum(st.p_hac6 * len(st), 1.0)
st = st.sort_values("b3", ascending=False)
st.to_csv(f"{OUT}/state_its.csv", index=False)
res["state_counts"] = dict(
    sig_pos_ols=int(((st.b3 > 0) & (st.p_ols < .05)).sum()),
    sig_pos_hac6=int(((st.b3 > 0) & (st.p_hac6 < .05)).sum()),
    sig_pos_bh_ols=int(((st.b3 > 0) & (st.q_ols < .05)).sum()),
    sig_pos_bh_hac6=int(((st.b3 > 0) & (st.q_hac6 < .05)).sum()),
    sig_pos_bonf_hac6=int(((st.b3 > 0) & (st.bonf_hac6 < .05)).sum()),
    sig_neg_hac6=int(((st.b3 < 0) & (st.p_hac6 < .05)).sum()))
print(res["state_counts"])
print(st.head(16).to_string())

# ---------- generation-sales gap ----------
gaps = []
for sid, df in state_data.items():
    rec12 = df.tail(12)
    pre, post = df[df.Date < SHOCK], df[df.Date >= SHOCK]
    gaps.append(dict(state=sid, avg_gen=rec12.gen_gwh.mean(),
                     avg_sales=rec12.sales_gwh.mean(),
                     gap=rec12.gen_gwh.mean() - rec12.sales_gwh.mean(),
                     pre_gap=pre.gen_gwh.mean() - pre.sales_gwh.mean(),
                     post_gap=post.gen_gwh.mean() - post.sales_gwh.mean()))
gp = pd.DataFrame(gaps)
gp["gap_pct"] = gp.gap / gp.avg_sales * 100
gp["gap_change"] = gp.post_gap - gp.pre_gap
gp = gp.sort_values("gap")
gp.to_csv(f"{OUT}/state_gap.csv", index=False)
res["gap_counts"] = dict(deficit=int((gp.gap < 0).sum()),
                         surplus=int((gp.gap > 0).sum()),
                         deficit_lt_500=int((gp.gap < -500).sum()))
print(res["gap_counts"])
print(gp.head(12).to_string())
print(gp.tail(12).to_string())

# ---------- scheduling game (notebook parameters; illustrative units) ----------
class GridGame:
    def __init__(self, stress=1.0, headroom=1.0):
        self.stress, self.headroom = stress, headroom
        self.V_train, self.V_infer = 150 * stress, 90 * stress
        self.tau_std, self.tau_surge = 25.0, 125 * stress
        self.P_curtail = 180 * (2.0 - min(headroom, 1.8))
        self.C_shift, self.C_battery = 20.0, 55.0

    def payoff_matrix(self, sds=True):
        M = {}
        M[('FC', 'PP')] = ((self.V_infer - self.tau_std) +
                           (0.5 * self.V_train - self.tau_std - self.C_shift),
                           self.tau_surge - 25) if sds else \
            ((self.V_train + self.V_infer) - self.tau_surge, self.tau_surge - 65)
        M[('FC', 'EC')] = (self.V_infer - self.tau_std, 45 * self.stress) \
            if sds else (-self.P_curtail, -self.P_curtail + 30)
        M[('LS', 'PP')] = ((self.V_train + self.V_infer) - self.tau_std -
                           self.C_shift, self.tau_std + 15)
        M[('LS', 'EC')] = ((self.V_train + self.V_infer) - self.C_battery,
                           55 * self.stress)
        return {k: (round(a, 1), round(b, 1)) for k, (a, b) in M.items()}

    def find_nash(self, M):
        eqs = []
        for dc in ['FC', 'LS']:
            for ut in ['PP', 'EC']:
                if M[(dc, ut)][0] >= M[('LS' if dc == 'FC' else 'FC', ut)][0] and \
                   M[(dc, ut)][1] >= M[(dc, 'EC' if ut == 'PP' else 'PP')][1]:
                    eqs.append(f'{dc},{ut}')
        return eqs

    def ew(self, M, p):
        return sum((0.6 if dc == 'FC' else 0.4) * ((1 - p) if ut == 'PP' else p)
                   * (a + b) for (dc, ut), (a, b) in M.items())

    def dividend(self, p, w=0.6):
        ml, ms = self.payoff_matrix(False), self.payoff_matrix(True)
        gain = self.ew(ms, p) - self.ew(ml, p)
        risk = min(a + b for a, b in ms.values()) - \
            min(a + b for a, b in ml.values())
        return w * gain + (1 - w) * risk, gain, risk


games = []
for _, r in st.head(10).iterrows():
    stress = max(1.0, 1.0 + r.b3 / 20.0)
    p = min(0.5, 0.15 + (stress - 1.0) * 0.12)
    g = GridGame(stress, r.headroom)
    div, gain, risk = g.dividend(p)
    games.append(dict(state=r.state, trend=r.b3, headroom=r.headroom,
                      stress=stress, p_curtail=p,
                      ew_legacy=g.ew(g.payoff_matrix(False), p),
                      ew_sds=g.ew(g.payoff_matrix(True), p),
                      ew_gain=gain, risk_elim=risk, dividend=div,
                      div_w05=g.dividend(p, 0.5)[0],
                      div_w07=g.dividend(p, 0.7)[0],
                      ne_legacy=';'.join(g.find_nash(g.payoff_matrix(False))),
                      ne_sds=';'.join(g.find_nash(g.payoff_matrix(True)))))
gm = pd.DataFrame(games)
gm.to_csv(f"{OUT}/scheduling_game.csv", index=False)
print(gm.to_string())
ex = GridGame(stress=float(gm.stress.iloc[0]),
              headroom=float(gm.headroom.iloc[0]))
res['example_payoffs'] = dict(
    state=gm.state.iloc[0], stress=float(gm.stress.iloc[0]),
    legacy={f'{a},{b}': v for (a, b), v in ex.payoff_matrix(False).items()},
    sds={f'{a},{b}': v for (a, b), v in ex.payoff_matrix(True).items()})

# ---------- transfers: original vs recalibrated ----------
def transfers(ac_fn, label, topn=10, max_sup=3):
    surp = gp[gp.gap > 100].sort_values('gap', ascending=False).head(topn).copy()
    defi = gp[gp.gap < -100].sort_values('gap').head(topn).copy()
    surp['mc'] = 25 + 1000 / (surp.gap + 50)
    defi['ac'] = defi.gap.apply(ac_fn)
    avail = {r.state: r.gap * 0.6 for r in surp.itertuples()}
    rows = []
    for d in defi.itertuples():
        rem = abs(d.gap) * 0.5
        cands = []
        for s in surp.itertuples():
            if avail[s.state] < 10:
                continue
            dist = ((META[d.state][0] - META[s.state][0]) ** 2 +
                    (META[d.state][1] - META[s.state][1]) ** 2) ** 0.5
            price = (s.mc + d.ac) / 2
            cands.append((price * (1 + dist * 0.005), s, price, dist))
        for _, s, price, dist in sorted(cands, key=lambda x: x[0])[:max_sup]:
            if rem <= 0:
                break
            vol = min(rem, avail[s.state] * 0.5)
            if vol < 5:
                continue
            rows.append(dict(exporter=s.state, importer=d.state, vol_gwh=vol,
                             mc=s.mc, ac=d.ac, price=price, dist_deg=dist,
                             welfare_musd=(d.ac - s.mc) * vol / 1000))
            avail[s.state] -= vol
            rem -= vol
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/transfers_{label}.csv", index=False)
    summ = dict(routes=len(t), vol=float(t.vol_gwh.sum()),
                welfare_musd=float(t.welfare_musd.sum()),
                price_min=float(t.price.min()), price_max=float(t.price.max()),
                price_vw=float((t.price * t.vol_gwh).sum() / t.vol_gwh.sum()))
    print(label, summ)
    print(t.sort_values('welfare_musd', ascending=False).to_string())
    return t, summ


# Original notebook AC implied >$1,100/MWh for VA — implausible; kept for
# comparison. Recalibrated: avoided retail+capacity cost, capped at
# $140/MWh (US avg retail ~$135/MWh, industrial ~$85, wholesale ~$25-55).
_, res['transfers_original'] = transfers(lambda g: 80 + abs(g) * 0.3, 'original')
_, res['transfers_recalibrated'] = transfers(
    lambda g: min(140.0, 60 + 0.025 * abs(g)), 'recalibrated')
_, res['transfers_ac100'] = transfers(lambda g: min(100.0, 50 + 0.02 * abs(g)),
                                      'ac100')
_, res['transfers_ac180'] = transfers(lambda g: min(180.0, 70 + 0.04 * abs(g)),
                                      'ac180')

# ---------- Shapley: top-5 surplus exporters serving deficit pool ----------
surp5 = gp[gp.gap > 100].sort_values('gap', ascending=False).head(5)
defi10 = gp[gp.gap < -100].sort_values('gap').head(10)


def v(S):
    supply = {r.state: (r.gap * 0.6, 25 + 1000 / (r.gap + 50))
              for r in surp5.itertuples() if r.state in S}
    needs = [(r.state, abs(r.gap) * 0.5, min(140.0, 60 + 0.025 * abs(r.gap)))
             for r in defi10.itertuples()]
    pairs = sorted(((ac - mc, s, d) for s, (av, mc) in supply.items()
                    for d, nd, ac in needs if ac > mc), reverse=True)
    sup = {s: av for s, (av, mc) in supply.items()}
    nd_ = {d: nd for d, nd, ac in needs}
    tot = 0.0
    for marg, s, d in pairs:
        vol = min(sup[s] * 0.5 if sup[s] == supply[s][0] else sup[s], nd_[d])
        if vol <= 0:
            continue
        tot += marg * vol / 1000
        sup[s] -= vol
        nd_[d] -= vol
    return tot


players = list(surp5.state)
shap = {p: 0.0 for p in players}
for p in players:
    others = [x for x in players if x != p]
    for r in range(len(others) + 1):
        for S in itertools.combinations(others, r):
            w = (math.factorial(len(S)) *
                 math.factorial(len(players) - len(S) - 1) /
                 math.factorial(len(players)))
            shap[p] += w * (v(set(S) | {p}) - v(set(S)))
res['shapley'] = dict(players=players, v_grand=v(set(players)),
                      allocations=shap,
                      standalone={p: v({p}) for p in players})
print(res['shapley'])

# ---------- siting ----------
divmap = dict(zip(gm.state, gm.dividend))
rows = []
for r in st.itertuples():
    H = min(100, max(0, (r.headroom - 0.5) * 100))
    G = max(0, 100 - abs(r.pct_growth) * 3)
    Cap = min(100, r.rec_gen / 50 * 10)
    N = min(100, divmap[r.state] / 3) if r.state in divmap else 50
    rows.append(dict(state=r.state, score=H * .35 + G * .20 + Cap * .25 + N * .20,
                     H=H, G=G, Cap=Cap, N=N, headroom=r.headroom,
                     pct_growth=r.pct_growth))
site = pd.DataFrame(rows).sort_values('score', ascending=False)
site.to_csv(f"{OUT}/siting.csv", index=False)
print(site.head(15).to_string())
res['siting_top10'] = site.head(10)[['state', 'score']].values.tolist()
res['siting_ranks'] = {s: int((site.score > site[site.state == s].score.iloc[0]).sum()) + 1
                       for s in ['VA', 'OH', 'TN', 'GA', 'TX', 'CA']}
print(res['siting_ranks'])

json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
print("DONE", res["data_through"])
