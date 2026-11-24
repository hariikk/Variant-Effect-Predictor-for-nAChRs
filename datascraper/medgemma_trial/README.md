# MedGemma / Gemma extraction trial

Self-contained trial to compare a biomedical LLM against the current
`qwen2.5:7b` extractor. Delete this folder to revert — it does not touch the
existing datascraper pipelines.

## Setup (one-time)

```bash
# laptop (MedGemma 4B needs ~6-8 GB)
ollama pull medgemma:4b
# GPU machine / cluster (MedGemma 27B needs ~20-22 GB, or use Gemma 3)
ollama pull medgemma:27b     # or: ollama pull gemma3:27b
```

Edit `config.py`:
- `MODEL = "medgemma:4b"` → the model you pulled.
- `BACKEND = "vllm"` + `VLLM_URL` if you use the cluster's vLLM instead of Ollama.

## Run

```bash
cd datascraper/medgemma_trial

# dry run: 3 papers, model you set in config
python extract.py --limit 3

# full run (resumable via checkpoint.json)
python extract.py

# compare against a gold set (see below)
python extract.py --evaluate
```

Input candidates come from
`data_curation/datascraper_results/papers_seen.csv`, filtered to
`do_not_fetch == False` (papers we don't already have data from). Output:
`extracted_medgemma.xlsx` (same column shape as the manual DB), checkpointed per
paper so it can be killed and resumed.

## Gold set

To actually *compare* MedGemma vs qwen2.5, make `gold_set.xlsx` with columns
`Reference(PMID), subunit, aa_position, initial_aa, new_aa, effect` — hand-verify
~30 rows from `../a try/extracted_mutations.xlsx`. Then run `--evaluate` for each
model's output. The result is mutation-level precision/recall/F1 plus
effect-agreement.

## Expected caveats

- MedGemma is gated on Hugging Face; `ollama pull medgemma:*` avoids the gate.
- Long papers are truncated to `MAX_TEXT_CHARS`; raise it if your GPU has room
  (raise `OLLAMA_NUM_CTX` too).
- Results are **research-use only** — not clinical evidence.
