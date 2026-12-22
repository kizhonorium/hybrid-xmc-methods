# Source search and validation pipeline and method map

Companion repository of the survey article "Hybrid methods for extreme multi-label classification with a hierarchical label structure" (S. S. Polos, Zaporizhzhia National University). It contains:
- the code and data used to find, verify and code the sources of the survey;
- a description of the source search and selection algorithm: [`docs/vidbir-dzherel.md`](docs/vidbir-dzherel.md);
- a web application that groups all sources by the classification scheme of the article, ⟨P, G, R, W, M⟩, and links to every source.

The documents in `docs/` are in Ukrainian, as are the source descriptions and coding notes in `lit/` and the console messages of most scripts. The web application is entirely in English.

## Quick start

```bash
uv sync                                  # environment: Python, matplotlib, numpy, ruff, black, mypy
uv run python webapp/build_data.py       # build the application data and check the control numbers
open webapp/index.html                   # open the application (no server or internet connection needed)
uv run python scripts/selection_flow.py  # counts at every search and selection step: 386 → 314 → 164 → 137
```

[uv](https://docs.astral.sh/uv/) is required. Without it: Python ≥ 3.10 and `pip install -r requirements.txt`, then the same commands without `uv run`.

`build_data.py` ends by printing the control numbers. They must match the article: 137 methods, 52 methods with hierarchy-aware losses or hierarchy constraints, 5 methods that meet three of the four conditions, and none that meets all four.

## Web application (`webapp/`)

A static application without dependencies: `index.html`, `app.js`, `style.css` and the generated `data.js`. The interface and all texts of the application are in English. Tabs:

| Tab | What it shows |
|---|---|
| Clusters by scheme | sources grouped by two chosen axes (P, G, R, W, M, search direction, relevance, verification, source type) |
| Projections | the five pairwise projections of the scheme, as in the article: P×R, G×R, R×M, G×P, G×W (85 cells); a cell opens the list of its methods |
| Profile similarity | hierarchical clustering of the methods (average linkage, Hamming distance over the five axes and the four conditions); a slider sets the number of clusters |
| Target cell | methods by the number of conditions met: multi-label setting, pipeline with label partitioning, L ≥ 100,000, penalty depends on d_T |
| L map | year and the largest number of labels L (logarithmic scale), coloured by the chosen axis |
| All sources | a sortable table of all 314 sources |

The filters on the left apply to every tab. A source card holds the links (DOI, arXiv, web page, PDF), the verification status, a description, the coding with a justification for each axis, L_max with its location in the text, the datasets and short quotations. The "CSV: 137 methods" button downloads `webapp/methods.csv`.

**English texts.** The pipeline data (`lit/`) stay in Ukrainian: the source descriptions, some of the coding notes, and the titles and authors of the Ukrainian-language sources. Their English text is stored in `webapp/en.json` (628 strings: source key → field → hash of the Ukrainian string and the English text), and `build_data.py` substitutes it during the build. If a string with Cyrillic letters has no English text, or the Ukrainian string has changed since it was translated, the builder stops and writes nothing; the matching entry of `en.json` must then be updated. For Ukrainian-language sources the title is given in translation with the mark "(in Ukrainian)" and the authors are transliterated; the original title and the original text of the quotations are shown in a tooltip. The terminology follows the English abstract of the article (label partitioning, origin of the structure, role of the structure, tail-handling algorithm, hierarchical distance).

## Source search and selection algorithm

Six steps: a search in 13 directions and an additional search (386 records) → removal of duplicates (314 sources) → check of the metadata against arXiv, Crossref, DBLP or the publisher's page → selection by relevance (164 sources, full text available for 144) → coding by the scheme ⟨P, G, R, W, M⟩ (137 methods and 27 other sources) → a control search before every conclusion that no publications exist. The search channels, the time window, the inclusion and exclusion criteria, the coding rules, the control papers and the limitations are described in [`docs/vidbir-dzherel.md`](docs/vidbir-dzherel.md). All counts are recomputed by `scripts/selection_flow.py`.

## Pipeline

The stages are described in [`docs/plan-execution.md`](docs/plan-execution.md); the contract (record structure, integrity rules) is in [`docs/spec-oglyad-article.md`](docs/spec-oglyad-article.md).

| Stage | Input → output | Code |
|---|---|---|
| 1. Search by direction | Claude agents with web search → `lit/search/<direction>.json` (13 directions of phase 1 + round 2, `r2-*`) | the agent prompts were not preserved; the record schema is §6 of the specification |
| 1a. Corrections with evidence | round 2 agents → `lit/corrections/*.json`, search logs `lit/facts/*.json` | — |
| 2. Consolidation and verification (gate 1) | `lit/search` + `lit/overrides.json` + `lit/corrections` → `lit/index.json`, `bib/master.bib`; arXiv API + Crossref, cache `lit/.verify-cache.json` | `scripts/consolidate_lit.py [--no-network]` |
| 3. Full texts | `lit/index.json` + waves `lit/waves/*.json` → `lit/pdf`, `lit/text` (not in the repository), manifest `lit/text/_manifest.json` | `scripts/fetch_texts.py --wave …`, `scripts/fetch_url.py` |
| 4. Reading cards and coding | full text → `lit/cards/<key>.md` + `<key>.json` (⟨P,G,R,W,M⟩, L_max with its location, flags, quotations of at most 15 words); the rules are in [`docs/codebook-adjudications.md`](docs/codebook-adjudications.md) | agents; one-off corrections `scripts/patch_r_axis.py`, `scripts/patch_card_fixes_20260915.py` |
| 5. Card validation and tables (gate 2) | cards → check of the allowed values, locations and quotation length; tables T6–T10 | `scripts/build_tables.py` |
| 6. Figures | cards, `lit/facts`, `lit/index.json` → figures of the article | `scripts/figures/fig01.py` … `fig10.py` (matplotlib); figures of the journal version: `FIG_VARIANT=bmj … fig01.py` (tree of the classifier DK 021:2015), `fig06_bmj.py` (number of methods in the cells of the scheme projections) |
| 7. Check of the citations in the text (gates 3–4) | article sections + index | `scripts/check_sections.py` (needs `article/sections`, which are not here) |

The pipeline scripts were copied from the working directory of the article; `scripts/selection_flow.py` and `webapp/build_data.py` were written for this repository. The scripts need the same folder layout (`lit/`, `bib/`, `scripts/`), so run them from the repository root.

The scripts that contact arXiv, Crossref, OpenAlex and publisher sites (`consolidate_lit.py` without `--no-network`, `fetch_texts.py`, `fetch_url.py`) take the contact address for the User-Agent header from the environment variable `XMC_CONTACT_EMAIL`:

```bash
XMC_CONTACT_EMAIL=you@example.org uv run python scripts/consolidate_lit.py
```

### Reproducibility (checked on 2026-12-22)

The check was run in a copy of the repository (Python 3.12, matplotlib 3.11, numpy 2.5) with the variables `SOURCE_DATE_EPOCH=0` and `PYTHONHASHSEED=0`.

- `uv run python scripts/consolidate_lit.py --no-network` produces `lit/index.json` and `bib/master.bib` that are byte-identical to the current files.
- `uv run python scripts/build_tables.py`: 164 cards, 0 validation problems; T6 = 137, T8 = 52, T9 = 52. The distribution over the axes matches Table 1 of the article.
- All 11 figure scripts finish without errors, and two runs in a row produce byte-identical files. The figures read the tables in `article/tables/preview/`, so run `build_tables.py` first.
- `fig10.py` also reads two tables of the full version of the article (`article/tables/T1_notation.md` and `T12_metrics_assumptions.md`). They are not in the repository, so this script does not run from a clean copy.

### Code quality

The code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) and [PEP 8](https://peps.python.org/pep-0008/): lines of at most 80 characters, type annotations, Google-style docstrings, comments and names in English. The console messages of most scripts, the figure labels and the notes that the scripts write into the cards stay in Ukrainian: they are data, not comments. Checks:

```bash
uv run ruff check .       # linter; the rules and exceptions are in pyproject.toml
uv run black --check .    # formatting
uv run mypy               # types, strict mode
```

### What is not in the repository

- `lit/pdf/` and `lit/text/`: the full texts of the papers. They are protected by copyright, so they stay only in the working directory (255 MB and 15 MB).
- The agent prompts of phases 1–2 and the query strings with their dates. The search records were preserved (`lit/search`), the queries themselves were not.
- The list of quotation trims for `patch_card_fixes_20260915.py`. It was a one-off working file and was not preserved; the trims themselves are recorded in the `_adjustments` field of the cards (type `quote_trim_15w`). The script accepts such a list through `--trims` and is kept as a record of a correction that has already been applied.
- The scripts that build the article (`build_bmj.py`, `build_acm_pdf.py`, `make_submission_bmj.sh`). They work with the article sources, which are not here.

## Structure

```
scripts/            pipeline code
  selection_flow.py counts at every search and selection step
  figures/          figures of the article
lit/
  search/           search outputs by direction (immutable)
  corrections/      round 2 corrections with evidence
  facts/            round 2 search logs
  waves/            batches for downloading the full texts
  cards/            reading cards: .md (text) and .json (coding)
  index.json        consolidated index of 314 records with the verification status
  overrides.json    manual curation
  .verify-cache.json  cache of the arXiv/Crossref responses (for --no-network)
  text/_manifest.json  manifest of the downloaded full texts
bib/master.bib      bibliography of the full version of the article
docs/               search and selection algorithm, plan, specification, coding rules (in Ukrainian)
webapp/             web application (in English), its builder and the English texts of the data (en.json)
pyproject.toml      dependencies and the settings of ruff, black and mypy; uv.lock pins the versions
LICENSE             MIT licence
```

## Publication

Repository: <https://github.com/kizhonorium/hybrid-xmc-methods>. The article refers to it in section 5.

For an archive with a DOI (Zenodo) a snapshot of the repository is enough:

```bash
git archive --format=zip -o online-appendix.zip HEAD
```

## License

[MIT](LICENSE). The licence covers the code and the data compiled by the author. The short quotations from the reviewed papers in `lit/cards/` (at most 15 words each) belong to their authors and are given for citation.
