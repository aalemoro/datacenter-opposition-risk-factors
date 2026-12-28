# Data-centre opposition in risk factors

**Do companies that build or power data centres warn their investors about local opposition?** · v0.1

![Paragraphs that mention permits, local opposition and moratoria, by firm and year](figures/mentions_by_firm_year.png)

## Why it matters

Choi and Hong, [*Data-Center Backlash and Political Risk to the AI Build-Out*](https://www.nber.org/papers/w36180) (NBER Working Paper 36180, December 2026), find that county board members in places with data-centre proposals were 24 to 38 percentage points less likely to seek re-election, or lost primary votes, in 2026, and that boards facing voters adopted moratoria. If local politics can stop a project, it is a risk for the firms that build data centres and for those that sell them power. This repository asks whether those firms say so in Item 1A of their annual reports.

## Results in plain words

**Permits come up often. Local opposition is rare and has only just started to appear more.** Of 9,761 paragraphs in 43 reports, 149 mention at least one of the three subjects, or 1.5%.

| Fiscal year | Reports | Zoning or permits | Local opposition | Moratorium |
| --- | --- | --- | --- | --- |
| 2021 | 8 | 21 | 2 | 2 |
| 2022 | 8 | 23 | 2 | 4 |
| 2023 | 8 | 26 | 2 | 2 |
| 2024 | 9 | 33 | 3 | 3 |
| 2025 | 10 | 39 | 6 | 4 |

- 📋 **All ten firms mention permits** in 2025.
- 🏘️ **Local opposition: 2 paragraphs in 2021, 6 in 2025.** Among the eight firms that filed every year the count stays at 2 until 2024 and then goes to 5. Three of the six are from Equinix, which writes of "increasing resistance to data center presence and expansion by local communities". In 2025 four of the ten firms mention it: Equinix, Digital Realty, Vistra and Talen.
- ⛔ **Moratoria are a data-centre subject.** Four of the six data-centre firms mention one in 2025, and no power producer does. The early mentions at Core Scientific are about cryptocurrency mining.
- 📏 **Size explains little.** One log point more in total assets goes with 0.56 more flagged paragraphs a year (95% interval −0.12 to 1.25, standard errors clustered by firm). The interval includes zero.

These are counts of a handful of paragraphs, and most are carried over word for word from the year before.

### How far can the labels be trusted?

The labels come from an open model, `qwen2.5:7b`, and **no person has checked them yet**. The sheet for that check is [labels/hand_check.csv](labels/hand_check.csv): 50 paragraphs, half of them flagged, without the model's answers. What can be said today:

- The quote that the model gives is word for word in the paragraph for 95% of the flagged ones.
- Beside a plain word list, the model finds 13 of the list's 17 paragraphs on opposition and 15 of its 20 on moratoria. It leaves out Vistra's pandemic moratoria on disconnecting customers and Equinix's "objections" to its climate goals, which are different subjects.
- **Permits are the weakest label.** The model and the list agree on 76 paragraphs out of 169 flagged by either. Reading the differences shows mistakes on both sides: the model counts NRG's licences for sales and marketing, and it misses a CoreWeave paragraph on "changes to legal or permitting requirements".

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
| `jupyter lab notebooks/explore.ipynb` | A walk through the results |
| `python -m pytest` | Runs the tests, with no network and no key |

The workflow **classify** (Actions tab) does the whole run in 20 parallel parts. It needs the repository secret `SEC_USER_AGENT`, and `ANTHROPIC_API_KEY` for Claude.

**About temperature 0.** Later Claude models refuse a request that sets the temperature, so the Claude default here is Haiku 4.5, which accepts it. The Claude path is covered by tests with a stand-in for the API and has not been run against the real one.

## Data

[SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces): 10-K documents and the `companyfacts` endpoint for total assets. The text of the filings is not in the repository.

## Limitations

- **This is descriptive.** The regression says whether larger firms write more such paragraphs. It has ten firms and says nothing about causes.
- Risk factors are written by lawyers and copied from year to year. A mention is not an event, and silence is not safety.
- Until the hand-check sheet is filled in, the accuracy of the model is unknown.
- One model, one prompt. The figures come from `qwen2.5:7b` on GitHub's machines ([the run](https://github.com/aalemoro/datacenter-opposition-risk-factors/actions/runs/52325777020)); another model would draw some lines elsewhere.
- Ten firms chosen by hand, not a sample of an industry.

## Next steps

- Fill in the hand-check sheet and report the agreement.
- Run Claude on the same paragraphs and compare the two models.
- Add the dates and places of real projects that were stopped, to see whether firms wrote about them before or after.

MIT licence. Not investment advice. Built with AI assistance.
