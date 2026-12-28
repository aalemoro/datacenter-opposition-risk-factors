"""The figures quoted in the README must be the ones in results/."""
from pathlib import Path

import pandas as pd

from classify import FLAGS

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
ANSWERS = pd.read_csv(ROOT / "results" / "classifications.csv")
YEARS = pd.read_csv(ROOT / "results" / "by_year.csv")
PANEL = pd.read_csv(ROOT / "results" / "firm_years.csv")


def test_table_by_year():
    for r in YEARS[YEARS["firms"] == "all"].itertuples():
        assert (f"| {r.year} | {r.reports} | {r.mentions_zoning_or_permitting} | {r.mentions_local_opposition} "
                f"| {r.mentions_moratorium} |") in README


def test_totals_and_quotes():
    flagged = ANSWERS[ANSWERS[FLAGS].any(axis=1)]
    assert f"Of {len(ANSWERS):,} paragraphs in {len(PANEL)} reports, {len(flagged)} mention" in README
    assert f"or {len(flagged) / len(ANSWERS):.1%}" in README
    assert f"{len(flagged) - flagged['paragraph_id'].nunique()} of the {len(flagged)} repeat" in README
    assert f"for {flagged['quote_found'].astype(bool).mean():.0%} of the flagged ones" in README


def test_firms_that_always_filed():
    steady = YEARS[YEARS["firms"] != "all"].sort_values("year")["mentions_local_opposition"].tolist()
    assert steady == [2, 2, 2, 2, 5]
    last = PANEL[PANEL["year"] == 2025]
    assert (last["mentions_zoning_or_permitting"] > 0).all()
    assert set(last.loc[last["mentions_local_opposition"] > 0, "ticker"]) == {"EQIX", "DLR", "VST", "TLN"}
    moratoria = last[last["mentions_moratorium"] > 0]
    assert len(moratoria) == 4 and set(moratoria["group"]) == {"data centres"}


def test_word_list():
    for flag, text in (("mentions_local_opposition", "13 of the list's 17"), ("mentions_moratorium", "15 of its 20")):
        both, words = (ANSWERS[flag] & ANSWERS[f"kw_{flag}"]).sum(), ANSWERS[f"kw_{flag}"].sum()
        assert [str(both), str(words)] == [w for w in text.replace("'", " ").split() if w.isdigit()] and text in README
    model, words = ANSWERS["mentions_zoning_or_permitting"], ANSWERS["kw_mentions_zoning_or_permitting"]
    assert f"agree on {(model & words).sum()} paragraphs out of {(model | words).sum()}" in README


def test_regression():
    row = pd.read_csv(ROOT / "results" / "regression.csv").set_index("outcome").loc["any_mention"]
    assert f"goes with {row.coefficient:.2f} more" in README
    assert f"{row.ci_low:.2f}".replace("-", "−") + f" to {row.ci_high:.2f}" in README
