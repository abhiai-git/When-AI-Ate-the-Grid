#!/usr/bin/env python3
"""Download EIA keyless bulk files and write tidy CSVs to results/.

Sources (same underlying data the EIA API serves; no API key needed):
  generation: EIA-923 state monthly generation (Total Electric Power
              Industry, all fuels)
  sales:      EIA-861M retail sales, TOTAL sector, by state

Sample: Jan 2018 through the latest published month.
"""
import hashlib
import os
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results")
os.makedirs(RAW, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

FILES = {
    "generation_monthly.xlsx":
        "https://www.eia.gov/electricity/data/state/generation_monthly.xlsx",
    "sales_revenue.xlsx":
        "https://www.eia.gov/electricity/data/eia861m/xls/sales_revenue.xlsx",
}


def download(name, url):
    path = os.path.join(RAW, name)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(name, "sha256", h)
    return path


def main():
    paths = {n: download(n, u) for n, u in FILES.items()}

    frames = []
    xl = pd.ExcelFile(paths["generation_monthly.xlsx"])
    for sh in xl.sheet_names:
        if not any(sh.startswith(str(y)) for y in range(2018, 2100)):
            continue
        df = pd.read_excel(xl, sh, skiprows=4)
        df = df[(df["TYPE OF PRODUCER"] == "Total Electric Power Industry") &
                (df["ENERGY SOURCE"] == "Total")]
        frames.append(df.iloc[:, [0, 1, 2, 5]].set_axis(
            ["YEAR", "MONTH", "STATE", "GENERATION (Megawatthours)"], axis=1))
    gen = pd.concat(frames)
    gen["Date"] = pd.to_datetime(dict(year=gen.YEAR, month=gen.MONTH, day=1))
    gen["gen_gwh"] = pd.to_numeric(
        gen["GENERATION (Megawatthours)"], errors="coerce") / 1000
    gen = gen[["Date", "STATE", "gen_gwh"]].dropna()

    sales = pd.read_excel(paths["sales_revenue.xlsx"],
                          sheet_name="Monthly-States", header=None, skiprows=3)
    sales = sales[[0, 1, 2, 21]]
    sales.columns = ["YEAR", "MONTH", "STATE", "sales_mwh"]
    sales = sales[pd.to_numeric(sales.YEAR, errors="coerce").notna()]
    sales["Date"] = pd.to_datetime(dict(year=sales.YEAR.astype(int),
                                        month=sales.MONTH.astype(int), day=1))
    sales["sales_gwh"] = pd.to_numeric(sales.sales_mwh, errors="coerce") / 1000
    sales = sales[["Date", "STATE", "sales_gwh"]].dropna()

    # Common sample: Jan 2018 .. latest month present in BOTH files.
    end = min(gen.Date.max(), sales.Date.max())
    for df, name in [(gen, "generation_tidy.csv"), (sales, "sales_tidy.csv")]:
        df = df[(df.Date >= "2018-01-01") & (df.Date <= end)]
        df.to_csv(os.path.join(OUT, name), index=False)
        print(name, len(df), df.Date.min().date(), df.Date.max().date())


if __name__ == "__main__":
    main()
