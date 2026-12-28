"""Check the model against a person.

python src/hand_check.py make    writes labels/hand_check.csv, 50 paragraphs to label
python src/hand_check.py score   compares your labels with the model, once filled in

The sheet does not show the model's answers. Half of the paragraphs were flagged by
the model and half were not, in random order. `score` weights the two halves back to
their real shares, because flagged paragraphs are rare in the reports.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from classify import FLAGS

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "labels" / "hand_check.csv"
SAMPLE = 50
YES, NO = {"1", "y", "yes", "true", "1.0"}, {"0", "n", "no", "false", "0.0"}


def draw_sample(answers: pd.DataFrame, texts: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    distinct = answers.drop_duplicates("paragraph_id")
    flagged = distinct[FLAGS].any(axis=1)
    half = min(SAMPLE // 2, int(flagged.sum()))
    chosen = pd.concat([distinct[flagged].sample(half, random_state=seed),
                        distinct[~flagged].sample(SAMPLE - half, random_state=seed)])
    sheet = chosen.sample(frac=1, random_state=seed).merge(
        texts.drop_duplicates("paragraph_id")[["paragraph_id", "text"]], on="paragraph_id")
    sheet = sheet[["paragraph_id", "ticker", "year", "text"]].reset_index(drop=True)
    for flag in FLAGS:
        sheet[f"human_{flag}"] = ""
    sheet["notes"] = ""
    return sheet


def read_label(value) -> bool | None:
    text = str(value).strip().lower()
    return True if text in YES else False if text in NO else None


def kappa(a: pd.Series, b: pd.Series, w: pd.Series) -> float:
    agree = w[a == b].sum() / w.sum()
    pa, pb = w[a].sum() / w.sum(), w[b].sum() / w.sum()
    chance = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if chance == 1 else (agree - chance) / (1 - chance)


def agreement(sheet: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    distinct = answers.drop_duplicates("paragraph_id")
    joined = sheet.merge(distinct[["paragraph_id", *FLAGS]], on="paragraph_id", validate="one_to_one")
    joined["stratum"] = joined[FLAGS].any(axis=1)
    population = distinct[FLAGS].any(axis=1).value_counts()
    rows = []
    for flag in FLAGS:
        human = joined[f"human_{flag}"].map(read_label)
        done = joined[human.notna()]
        if done.empty:
            continue
        person, model = human[done.index].astype(bool), done[flag].astype(bool)
        weight = done["stratum"].map(population / done["stratum"].value_counts()).astype(float)
        rows.append({
            "label": flag, "labelled": len(done), "agree": int((person == model).sum()),
            "agreement_in_sheet": (person == model).mean(),
            "agreement_weighted": weight[person == model].sum() / weight.sum(),
            "kappa_weighted": kappa(person, model, weight),
            "model_yes": int(model.sum()), "of_which_right": int((model & person).sum()),
            "person_yes": int(person.sum()), "of_which_found": int((model & person).sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["make", "score"])
    parser.add_argument("--force", action="store_true", help="overwrite a sheet that already has labels")
    args = parser.parse_args()
    answers = pd.read_csv(ROOT / "results" / "classifications.csv")
    if args.action == "make":
        if SHEET.exists() and not args.force:
            old = pd.read_csv(SHEET, dtype=str)
            if old[[f"human_{f}" for f in FLAGS]].notna().any(axis=None):
                raise SystemExit("The sheet already has labels. Use --force to replace it.")
        SHEET.parent.mkdir(exist_ok=True)
        # utf-8-sig so that Excel reads the accents and quotation marks
        draw_sample(answers, pd.read_csv(ROOT / "data" / "paragraphs.csv")).to_csv(SHEET, index=False, encoding="utf-8-sig")
        print(f"{SAMPLE} paragraphs written to {SHEET.relative_to(ROOT)}. Fill in the human_ columns with 1 or 0.")
        return
    table = agreement(pd.read_csv(SHEET, dtype=str, encoding="utf-8-sig"), answers)
    if table.empty:
        raise SystemExit("No labels yet: fill in the human_ columns of labels/hand_check.csv with 1 or 0.")
    table.to_csv(ROOT / "results" / "agreement.csv", index=False, float_format="%.4f")
    print(table.round(2).T.to_string(header=False))


if __name__ == "__main__":
    main()
