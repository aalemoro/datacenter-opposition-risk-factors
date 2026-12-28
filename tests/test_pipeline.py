import json

import numpy as np
import pandas as pd
import pytest

import llm
from analyse import firm_years, regress
from build_paragraphs import aligned_year
from classify import FLAGS, SCHEMA, clean, shard
from collect import keyword_flags
from hand_check import agreement, draw_sample, read_label
from risk_factors import paragraphs

LONG = "We need zoning approval and permits for every new data center that we build, and they may be refused."


def page(*blocks: str) -> bytes:
    return ("<html><body>" + "".join(f"<div>{b}</div>" for b in blocks) + "</body></html>").encode()


def test_section_is_cut_between_its_own_headings():
    html = page("Item 1A.", "Risk Factors", "Item 1B.", "ITEM 1A. RISK FACTORS", LONG, "Short line.",
                "ITEM 1B. UNRESOLVED STAFF COMMENTS", LONG + " Not a risk factor.")
    assert paragraphs(html) == [LONG]


def test_section_may_come_after_item_3():
    html = page("Item 1A.", "Item 1B.", "ITEM 3. LEGAL PROCEEDINGS", "ITEM 1A. RISK FACTORS", LONG, "ITEM 4. MINE SAFETY DISCLOSURES")
    assert paragraphs(html) == [LONG]


def test_a_sentence_cut_by_a_page_break_is_joined():
    first, second = LONG[:50].rsplit(" ", 1)[0], LONG[:50].rsplit(" ", 1)[1] + LONG[50:]
    html = page("ITEM 1A. RISK FACTORS", first, "23", "Table of Contents", second, "ITEM 1B.")
    assert paragraphs(html) == [LONG]


def test_nested_blocks_are_read_once():
    html = page("ITEM 1A. RISK FACTORS", f"<div><p>{LONG}</p></div>", "ITEM 1B.")
    assert paragraphs(html) == [LONG]


def test_years():
    assert [aligned_year(p) for p in ("2025-12-31", "2026-05-31", "2022-05-31")] == [2025, 2025, 2021]


def answer(*values, quote=""):
    return {**dict(zip(FLAGS, values)), "quote": quote}


def test_a_quote_is_checked_against_the_paragraph():
    assert clean(answer(False, True, False, quote="zoning approval, and permits"), LONG)["quote_found"] is True
    assert clean(answer(False, True, False, quote="residents object"), LONG)["quote_found"] is False
    assert clean(answer(False, False, False, quote="anything"), LONG) == {**answer(False, False, False), "quote_found": None}
    with pytest.raises(llm.LLMError):
        clean(answer("yes", True, False), LONG)


def test_shards_cover_everything_once():
    table = pd.DataFrame({"x": range(23)})
    assert sorted(pd.concat([shard(table, f"{i}/5") for i in range(1, 6)])["x"]) == list(range(23))


def test_temperature_is_zero_where_the_model_accepts_it():
    assert llm.anthropic_request("claude-haiku-4-5", "", "", SCHEMA, 200)["temperature"] == 0
    assert "temperature" not in llm.anthropic_request("claude-haiku-5-5", "", "", SCHEMA, 200)
    assert llm.ollama_request("qwen2.5:7b", "", "", SCHEMA, 200)["options"]["temperature"] == 0


def test_ask_reads_the_answer_of_claude(monkeypatch):
    sent = {}

    def fake_post(url, headers, body):
        sent.update(url=url, headers=headers, body=body)
        return {"content": [{"type": "text", "text": json.dumps(answer(False, True, False))}]}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_post", fake_post)
    assert llm.ask("anthropic", "claude-haiku-4-5", "system", LONG, SCHEMA)["mentions_zoning_or_permitting"] is True
    assert sent["body"]["output_config"]["format"]["schema"] == SCHEMA


def test_word_list():
    flags = keyword_flags("Residents oppose the project and the county adopted a moratorium.")
    assert flags == {"kw_mentions_local_opposition": True, "kw_mentions_zoning_or_permitting": False, "kw_mentions_moratorium": True}


def test_regression_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    rows = [{"ticker": t, "year": y, "log_assets": a, "count": 3 * a + 2 * (y - 2021) + rng.normal(0, 0.01)}
            for t, a in zip("ABCDEFGHIJ", np.linspace(20, 25, 10)) for y in range(2021, 2026)]
    fit = regress(pd.DataFrame(rows), "count")
    assert fit["coefficient"] == pytest.approx(3, abs=0.01)
    assert (fit["reports"], fit["firms"]) == (50, 10)


def sample_answers(n=400, flagged=40):
    table = pd.DataFrame({"paragraph_id": [f"p{i}" for i in range(n)], "ticker": "AAA", "year": 2025})
    for flag in FLAGS:
        table[flag] = False
        table[f"kw_{flag}"] = False
    table.loc[: flagged - 1, "mentions_zoning_or_permitting"] = True
    return table


def test_firm_years_counts_a_paragraph_once():
    answers = sample_answers()
    answers.loc[0, "mentions_moratorium"] = True
    reports = pd.DataFrame({"ticker": ["AAA"], "year": [2025], "total_assets_usd": [1e9]})
    assert firm_years(answers, reports).iloc[0]["any_mention"] == 40


def test_hand_check_hides_the_answers_and_weights_the_halves():
    answers = sample_answers()
    texts = pd.DataFrame({"paragraph_id": answers["paragraph_id"], "text": LONG})
    sheet = draw_sample(answers, texts)
    assert len(sheet) == 50 and not set(FLAGS) & set(sheet.columns)
    model = answers.set_index("paragraph_id")["mentions_zoning_or_permitting"]
    assert sheet["paragraph_id"].map(model).sum() == 25
    assert agreement(sheet, answers).empty
    # A person who disagrees with every flagged paragraph and agrees with the others.
    sheet["human_mentions_zoning_or_permitting"] = "0"
    row = agreement(sheet, answers).iloc[0]
    assert row["agreement_in_sheet"] == 0.5
    assert row["agreement_weighted"] == pytest.approx(0.9)
    assert [read_label(v) for v in ("1", "yes", "0", "", "nan")] == [True, True, False, None, None]
