"""Classify every distinct paragraph once: python src/classify.py --provider anthropic

Most paragraphs return word for word the next year, so each distinct text is sent
once and its answer is used for every report that contains it. Answers are written
as they arrive: a run that stops can be started again and goes on from there.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

import llm

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ["mentions_local_opposition", "mentions_zoning_or_permitting", "mentions_moratorium"]
SCHEMA = {
    "type": "object",
    "properties": {**{flag: {"type": "boolean"} for flag in FLAGS}, "quote": {"type": "string"}},
    "required": [*FLAGS, "quote"],
    "additionalProperties": False,
}
PROMPT = (ROOT / "src" / "prompt.txt").read_text(encoding="utf-8").strip()


def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def clean(answer: dict, paragraph: str) -> dict:
    """Check the types and say whether the quote really is in the paragraph."""
    flags = {flag: answer[flag] for flag in FLAGS}
    if not all(isinstance(value, bool) for value in flags.values()):
        raise llm.LLMError(f"Not the schema: {answer}")
    quote = str(answer.get("quote", "")).strip() if any(flags.values()) else ""
    found = bool(_plain(quote)) and _plain(quote) in _plain(paragraph)
    return {**flags, "quote": quote, "quote_found": found if any(flags.values()) else None}


def shard(table: pd.DataFrame, text: str) -> pd.DataFrame:
    index, count = map(int, text.split("/"))
    if not 1 <= index <= count:
        raise SystemExit("--shard takes i/n with 1 <= i <= n")
    return table.iloc[index - 1::count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=["anthropic", "ollama"], default="anthropic")
    parser.add_argument("--model", help="default: claude-haiku-4-5, or qwen2.5:7b with ollama")
    parser.add_argument("--shard", default="1/1", help="do part i of n, for example 2/20")
    parser.add_argument("--limit", type=int, help="stop after this many paragraphs, to try it out")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "answers")
    args = parser.parse_args()
    model = args.model or llm.DEFAULT_MODEL[args.provider]

    table = pd.read_csv(ROOT / "data" / "paragraphs.csv").drop_duplicates("paragraph_id").sort_values("paragraph_id")
    table = shard(table, args.shard)[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{re.sub(r'[^A-Za-z0-9.]+', '-', model)}__{args.shard.replace('/', '-of-')}.jsonl"
    done = {json.loads(line)["paragraph_id"] for line in path.open(encoding="utf-8")} if path.exists() else set()

    started, failed = time.time(), 0
    with path.open("a", encoding="utf-8") as out:
        for number, row in enumerate(table.itertuples(), 1):
            if row.paragraph_id in done:
                continue
            try:
                answer = clean(llm.ask(args.provider, model, PROMPT, row.text, SCHEMA), row.text)
            except (llm.LLMError, KeyError) as error:
                failed += 1
                print(f"{row.paragraph_id}: {error}", flush=True)
                if failed > 20:
                    raise SystemExit("More than 20 failures, stopping.") from error
                continue
            out.write(json.dumps({"paragraph_id": row.paragraph_id, "model": model, **answer}, ensure_ascii=False) + "\n")
            out.flush()
            if number % 25 == 0:
                print(f"{number}/{len(table)}  {(time.time() - started) / number:.1f} s each", flush=True)
    print(f"{path.name}: {len(table)} paragraphs, {failed} failed, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
