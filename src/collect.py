"""Join the answers to the reports: python src/collect.py

Writes results/classifications.csv with one row per paragraph and report. The text
of the filings stays in data/; only the short quotes of flagged paragraphs are kept.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from classify import FLAGS

ROOT = Path(__file__).resolve().parents[1]

# A word list that needs no model, to see what the model adds.
KEYWORDS = {
    "mentions_local_opposition": r"(local|community|public|resident\w*|neighbo\w+|landowner\w*|activist\w*)[^.]{0,80}(oppos\w+|object\w*|protest\w*|resist\w+)"
                                 r"|(oppos\w+|objection\w*|protest\w*|resist\w+)[^.]{0,80}(local|communit\w+|public|resident\w*|neighbo\w+|landowner\w*|activist\w*)",
    "mentions_zoning_or_permitting": r"zoning|land[- ]use|\bsiting\b|permitting|(construction|building|environmental|operating) (permit|licen[sc]e|approval)s?",
    "mentions_moratorium": r"moratori\w+",
}


def keyword_flags(text: str) -> dict:
    return {f"kw_{flag}": bool(re.search(pattern, text, re.I)) for flag, pattern in KEYWORDS.items()}


def load_answers(folder: Path, model: str | None = None) -> pd.DataFrame:
    rows = [json.loads(line) for path in sorted(folder.glob("*.jsonl")) for line in path.open(encoding="utf-8")]
    if not rows:
        raise SystemExit(f"No answers in {folder}: run src/classify.py first.")
    answers = pd.DataFrame(rows)
    if model:
        answers = answers[answers["model"] == model]
    if answers["model"].nunique() != 1:
        raise SystemExit(f"Answers of several models: choose one with --model {sorted(answers['model'].unique())}")
    return answers.drop_duplicates("paragraph_id", keep="last")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", type=Path, default=ROOT / "data" / "answers")
    parser.add_argument("--model")
    args = parser.parse_args()
    paragraphs = pd.read_csv(ROOT / "data" / "paragraphs.csv")
    merged = paragraphs.merge(load_answers(args.answers, args.model), on="paragraph_id", how="left")
    missing = merged["model"].isna().sum()
    if missing:
        print(f"Warning: {missing} of {len(merged)} paragraphs have no answer and are left out.")
        merged = merged.dropna(subset=["model"])
    keywords = pd.DataFrame([keyword_flags(t) for t in merged["text"]], index=merged.index)
    out = pd.concat([merged.drop(columns="text"), keywords], axis=1).sort_values(["ticker", "year", "position"])
    out[FLAGS] = out[FLAGS].astype(bool)
    out.to_csv(ROOT / "results" / "classifications.csv", index=False)
    flagged = out[out[FLAGS].any(axis=1)]
    print(f"{len(out)} paragraphs, {len(flagged)} flagged; quote found in the text for "
          f"{flagged['quote_found'].astype(bool).mean():.0%} of them")
    print(pd.DataFrame({"model": out[FLAGS].sum(), "word list": [out[f"kw_{f}"].sum() for f in FLAGS],
                        "both": [(out[f] & out[f"kw_{f}"]).sum() for f in FLAGS]}).to_string())


if __name__ == "__main__":
    main()
