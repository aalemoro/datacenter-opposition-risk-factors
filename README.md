# Data-centre opposition in risk factors

**Do companies that build or power data centres warn their investors about local opposition?** · v0.1

> ⏳ **Results pending.** The classification of all paragraphs is running on GitHub's machines. Tables and the figure are added here when it ends, from its output.

## Why it matters

Choi and Hong, [*Data-Center Backlash and Political Risk to the AI Build-Out*](https://www.nber.org/papers/w36180) (NBER Working Paper 36180, December 2026), find that county board members in places with data-centre proposals were 24 to 38 percentage points less likely to seek re-election, or lost primary votes, in 2026, and that boards facing voters adopted moratoria. If local politics can stop a project, it is a risk for the firms that build data centres and for those that sell them power. This repository asks whether those firms say so in Item 1A of their annual reports.

## How it works

1. Download the 10-Ks of ten listed firms for the last five fiscal years: 43 reports, because CoreWeave has filed one and Talen two in the period.
2. Cut out Item 1A and split it into 9,761 paragraphs, of which 5,085 are distinct. Most text returns unchanged the next year.
3. Send each distinct paragraph to a language model with a [fixed prompt](src/prompt.txt), temperature 0 and a fixed JSON schema: `mentions_local_opposition`, `mentions_zoning_or_permitting`, `mentions_moratorium`, `quote`. The code checks that the quote is in the paragraph.
4. Count flagged paragraphs by firm and year, beside a plain word list, and regress the count on log total assets with year fixed effects.

| Data centres | Power |
| --- | --- |
| Equinix, Digital Realty, Iron Mountain, Applied Digital, Core Scientific, CoreWeave | Vistra, Constellation, NRG Energy, Talen Energy |

## Run it

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your@email.com" ANTHROPIC_API_KEY="your-key"
python src/build_paragraphs.py && python src/classify.py && python src/collect.py && python src/analyse.py
```

Python 3.11. No key? Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b` and use `python src/classify.py --provider ollama`. It took about 16 seconds a paragraph on four CPU cores, so expect most of a day on a laptop without a GPU.

| Command | What it does |
| --- | --- |
| `python src/build_paragraphs.py` | Downloads the reports, writes `data/paragraphs.csv` and `results/reports.csv` |
| `python src/classify.py` | Asks the model; can be stopped and started again. `--limit 20` tries it out |
| `python src/collect.py` | Joins the answers to the reports in `results/classifications.csv` |
| `python src/analyse.py` | Counts, regression and figure |
| `python src/hand_check.py make` | Writes 50 paragraphs to label by hand, without the model's answers |
| `python src/hand_check.py score` | Compares the hand labels with the model |
| `python -m pytest` | Runs the tests, with no network and no key |

The workflow **classify** (Actions tab) does the whole run in 20 parallel parts. It needs the repository secret `SEC_USER_AGENT`, and `ANTHROPIC_API_KEY` for Claude.

**About temperature 0.** Later Claude models refuse a request that sets the temperature, so the Claude default here is Haiku 4.5, which accepts it. The Claude path is covered by tests with a stand-in for the API and has not been run against the real one.

## Data

[SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces): 10-K documents and the `companyfacts` endpoint for total assets. The text of the filings is not in the repository.

## Limitations

- **This is descriptive.** The regression says whether larger firms write more such paragraphs. It has ten firms and says nothing about causes.
- Risk factors are written by lawyers and copied from year to year. A mention is not an event, and silence is not safety.
- Until the hand-check sheet is filled in, the accuracy of the model is unknown.
- Ten firms chosen by hand, not a sample of an industry.

MIT licence. Not investment advice. Built with AI assistance.
