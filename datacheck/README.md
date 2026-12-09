# datacheck — audit curated nAChR variants against their source papers

Checks every single-substitution row in the curated data against the paper it
came from, using the **unmapped** (original reported) position so it lines up
with the paper's numbering. Flags three kinds of problem:

1. **double/triple mutants recorded as single** — the paper studied the variant
   as part of a compound construct (e.g. `S248F+L251T`), but we recorded a lone
   `S248F`.
2. **position / amino-acid mismatch** — the paper reports a different residue or
   substitution than we recorded.
3. **effect mismatch** — the paper's GOF/LOF/no-net-effect disagrees with ours.

## How it works

```
raw workbooks (unmapped positions + DOI/PMID)
   └─ build_variants(): combine, dedupe, keep single-substitutions
        └─ group by PMID
             └─ fetch full text (PMC Open Access → Unpaywall; paywalled → skip)
                  └─ qwen2.5:7b verifies each variant (batched)
                       └─ datacheck_report.xlsx (+ clickable DOIs/PMIDs)
```

## Run

```bash
cd datacheck
pip install requests pdfplumber python-dotenv openpyxl pandas   # if not already
python main.py                # full run (resumable via datacheck_checkpoint.json)
python main.py --limit 5      # first 5 papers (smoke test)
python main.py --pmid 35600303  # one paper (debug)
```

- Requires **Ollama running** with `qwen2.5:7b-instruct` pulled (`ollama serve`).
- Resumable: `datacheck_checkpoint.json` records which PMIDs are done, so an
  interrupted run picks up where it left off.
- Paywalled papers (no open-access full text) are marked `inaccessible` in the
  report rather than guessed at.

## Output

`output/datacheck_report.xlsx` — one row per variant with columns:

| column | meaning |
|---|---|
| `single_or_multi` | `single` / `multi` / `inaccessible` |
| `mutation_correct` | true/false — position+AA match the paper |
| `effect_correct` | true/false — GOF/LOF/NNE match the paper |
| `actual` | what the LLM says the paper actually reports |
| `source` | `pmc` / `unpaywall_pdf` / `unpaywall_html` / (reason) |

Sort/filter on `single_or_multi = multi` or `mutation_correct = false` to find
the rows that need manual correction.
