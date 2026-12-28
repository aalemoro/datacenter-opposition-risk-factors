"""Counts by firm and year, the regression and the figure: python src/analyse.py"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import plot
from classify import FLAGS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def firm_years(answers: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    """One row per report: how many paragraphs carry each flag, and any of them."""
    answers = answers.assign(any_mention=answers[FLAGS].any(axis=1),
                             kw_any_mention=answers[[f"kw_{f}" for f in FLAGS]].any(axis=1))
    columns = [*FLAGS, "any_mention", *[f"kw_{f}" for f in FLAGS], "kw_any_mention"]
    counts = answers.groupby(["ticker", "year"])[columns].sum().reset_index()
    out = reports.merge(counts, on=["ticker", "year"], how="left", validate="one_to_one")
    out["log_assets"] = np.log(out["total_assets_usd"])
    return out


def regress(panel: pd.DataFrame, outcome: str) -> dict:
    """OLS of a count on log total assets with year effects.

    The standard error is clustered by firm. With ten firms it is a rough guide,
    so the coefficient without each firm in turn is reported beside it.
    """
    data = panel.dropna(subset=["log_assets", outcome]).copy()
    data["firm_id"] = data["ticker"].astype("category").cat.codes
    formula = f"{outcome} ~ log_assets + C(year)"
    fit = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data["firm_id"]}, use_t=True)
    low, high = fit.conf_int().loc["log_assets"]
    without = [smf.ols(formula, data[data["ticker"] != t]).fit().params["log_assets"] for t in data["ticker"].unique()]
    return {"outcome": outcome, "coefficient": fit.params["log_assets"], "se_clustered": fit.bse["log_assets"],
            "ci_low": low, "ci_high": high, "p_value": fit.pvalues["log_assets"], "r_squared": fit.rsquared,
            "reports": int(fit.nobs), "firms": data["ticker"].nunique(),
            "lowest_leaving_one_firm_out": min(without), "highest_leaving_one_firm_out": max(without)}


def by_year(panel: pd.DataFrame) -> pd.DataFrame:
    """Totals by year, for all firms and for those that filed in every year."""
    filed = panel.groupby("ticker")["year"].nunique()
    always = panel["ticker"].map(filed) == panel["year"].nunique()
    columns = [*FLAGS, "any_mention", "paragraphs"]
    parts = []
    for name, part in (("all", panel), ("filed every year", panel[always])):
        totals = part.groupby("year")[columns].sum()
        totals.insert(0, "reports", part.groupby("year").size())
        parts.append(totals.reset_index().assign(firms=name))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    panel = firm_years(pd.read_csv(RESULTS / "classifications.csv"), pd.read_csv(RESULTS / "reports.csv"))
    table = pd.DataFrame([regress(panel, o) for o in ("any_mention", *FLAGS, "kw_any_mention")])
    panel.drop(columns="url").to_csv(RESULTS / "firm_years.csv", index=False, float_format="%.6g")
    table.to_csv(RESULTS / "regression.csv", index=False, float_format="%.6g")
    by_year(panel).to_csv(RESULTS / "by_year.csv", index=False)
    plot.draw(panel, ROOT / "figures" / "mentions_by_firm_year.png")
    print(panel.pivot(index="ticker", columns="year", values="any_mention").to_string())
    print(by_year(panel).to_string(index=False))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
