"""Config for the MedGemma/Gemma extraction trial.

This is a self-contained trial — it does NOT touch the existing `a try/` or
`human_automation/` pipelines. If it doesn't work, delete this folder.

Two backends are supported:
  - "ollama"  (local GPU/CPU): medgemma:4b, medgemma:27b, gemma3:27b, qwen2.5:7b
  - "vllm"    (cluster):        an OpenAI-compatible vLLM endpoint
"""

from pathlib import Path

TRIAL_DIR = Path(__file__).resolve().parent
REPO_DIR = TRIAL_DIR.parent.parent

# ── backend ──────────────────────────────────────────────────────────────────
BACKEND = "ollama"          # "ollama" or "vllm"
MODEL = "medgemma:4b"       # try medgemma:27b / gemma3:27b / qwen2.5:7b on GPU

OLLAMA_URL = "http://localhost:11434"
OLLAMA_NUM_CTX = 16384       # context window (tokens). 16K keeps qwen2.5:7b inside 6 GB VRAM.
OLLAMA_NUM_PREDICT = 4096    # max generated tokens
OLLAMA_TIMEOUT = 600
TEMPERATURE = 0.1

# vLLM / OpenAI-compatible (cluster). Fill these when BACKEND == "vllm".
VLLM_URL = "http://localhost:8000/v1"
VLLM_API_KEY = ""            # usually "EMPTY" for a bare vLLM server

MAX_RETRIES = 3
MAX_TEXT_CHARS = 50000      # hard cap on paper text sent to the model (~13K tokens)

# NCBI/Unpaywall API etiquette (set your own email for higher rate limits).
NCBI_EMAIL = "researcher@example.com"

# ── input / output ───────────────────────────────────────────────────────────
# Which papers to extract. Point at a CSV/Excel with a `PMID` column, e.g. the
# "unexplored candidates" from data_curation/datascraper_results/papers_seen.csv
# filtered to do_not_fetch == False.
CANDIDATES = REPO_DIR / "data_curation" / "datascraper_results" / "papers_seen.csv"

OUTPUT_XLSX = TRIAL_DIR / "extracted_medgemma.xlsx"
CHECKPOINT = TRIAL_DIR / "checkpoint.json"
GOLD_FILE = TRIAL_DIR / "gold_set.xlsx"   # optional, for --evaluate

# ── extraction schema ────────────────────────────────────────────────────────
ALL_SUBUNITS = [
    "CHRNA1", "CHRNA2", "CHRNA3", "CHRNA4", "CHRNA5", "CHRNA6", "CHRNA7",
    "CHRNA9", "CHRNA10", "CHRNB1", "CHRNB2", "CHRNB3", "CHRNB4",
    "CHRND", "CHRNE", "CHRNG",
]
VALID_MOD_TYPES = ["Substitution", "Frameshift", "Stop", "Deletion"]
VALID_EFFECTS = ["LOF", "GOF", "No net effect"]
VALID_SPECIES = ["Human", "Mouse", "Rat", "Other"]

# JSON schema that forces the local model to return a bare array of objects.
OLLAMA_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "species": {"type": "string", "enum": VALID_SPECIES},
            "subunit": {"type": "string", "enum": ALL_SUBUNITS},
            "modification_type": {"type": "string", "enum": VALID_MOD_TYPES},
            "aa_position": {"type": "integer"},
            "initial_aa": {"type": "string"},
            "new_aa": {"type": "string"},
            "effect": {"type": "string", "enum": VALID_EFFECTS},
            "measuring_technique": {"type": "string"},
            "pathology": {"type": "string"},
        },
        "required": ["species", "subunit", "modification_type", "aa_position",
                     "initial_aa", "new_aa", "effect"],
    },
}
