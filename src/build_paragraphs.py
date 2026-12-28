"""Download the 10-Ks and write data/paragraphs.csv: python src/build_paragraphs.py"""
from __future__ import annotations

import hashlib
from datetime import date, timedelta

import pandas as pd

import edgar
from firms import FIRMS, FIRST_PERIOD
from risk_factors import paragraphs

ROOT = edgar.DATA.parent


def paragraph_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def aligned_year(period: str) -> int:
    """Calendar year with the midpoint of the fiscal year (May 2026 -> 2025)."""
    return (date.fromisoformat(period) - timedelta(days=183)).year


def total_assets(facts: dict, period: str) -> float | None:
    entries = facts["facts"]["us-gaap"].get("Assets", {}).get("units", {}).get("USD", [])
    matches = [e for e in entries if e["end"] == period and e["form"] in ("10-K", "10-K/A")]
    return max(matches, key=lambda e: e["filed"])["val"] if matches else None


def main() -> None:
    rows, reports = [], []
    for ticker, firm in FIRMS.items():
        facts = edgar.company_facts(firm["cik"])
        for report in edgar.filings(firm["cik"], "10-K"):
            if report["period"] < FIRST_PERIOD:
                continue
            found = paragraphs(edgar.fetch(report["url"]))
            if len(found) < 50:
                raise SystemExit(f"Only {len(found)} paragraphs in {report['url']}: check the section headings")
            year = aligned_year(report["period"])
            for position, text in enumerate(found, 1):
                rows.append({"paragraph_id": paragraph_id(text), "ticker": ticker, "year": year,
                             "fiscal_year_end": report["period"], "position": position, "text": text})
            reports.append({"ticker": ticker, "firm": firm["name"], "group": firm["group"], "year": year,
                            "fiscal_year_end": report["period"], "paragraphs": len(found),
                            "words": sum(len(t.split()) for t in found),
                            "total_assets_usd": total_assets(facts, report["period"]), "url": report["url"]})
            print(f"{ticker:5} {report['period']}  {len(found):4} paragraphs")
    edgar.DATA.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(edgar.DATA / "paragraphs.csv", index=False)
    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(reports).to_csv(ROOT / "results" / "reports.csv", index=False)
    print(f"{len(reports)} reports, {len(table)} paragraphs, {table['paragraph_id'].nunique()} distinct")


if __name__ == "__main__":
    main()
