"""
Configuration for the datacheck tool.

Self-contained data-audit pipeline: takes the *unmapped* curated variant rows
(original reported positions, as they appear in the source papers), fetches each
paper's full text from legal open-access sources, and asks a local Ollama model
to verify each row against the paper — flagging rows where the mutation is
actually a double/triple mutant, or where position / amino-acid / effect disagree.

No API tokens needed: the checker runs on local Ollama (qwen2.5:7b-instruct).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent            # .../datacheck
REPO_DIR = BASE_DIR.parent                            # repo root

# Credentials / keys (optional; Unpaywall + PMC work without a key, but PMC
# efetch rate-limits more gently with an NCBI email).
load_dotenv(REPO_DIR / "datascraper" / ".env")
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")
UNPAYWALL_EMAIL = NCBI_EMAIL

# ── Ollama (local, free, unlimited) ──────────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "32768"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "8192"))
OLLAMA_MAX_CHARS = 50000           # truncate paper text to fit the context window
OLLAMA_TIMEOUT = 900               # local generation can be slow
VARIANTS_PER_CALL = 12             # batch this many variants into one LLM call

# ── Inputs ───────────────────────────────────────────────────────────────────
# The three hand-curated source workbooks (unmapped / original reported positions).
RAW_WORKBOOKS = [
    REPO_DIR / "data_curation" / "raw" / "human_batch1.xlsx",
    REPO_DIR / "data_curation" / "raw" / "human_batch2.xlsx",
    REPO_DIR / "data_curation" / "raw" / "mouse.xlsx",
]

# ── Outputs ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = BASE_DIR / "output"
REPORT_EXCEL = OUTPUT_DIR / "datacheck_report.xlsx"
INACCESSIBLE_EXCEL = OUTPUT_DIR / "datacheck_inaccessible.xlsx"
CHECKPOINT_FILE = BASE_DIR / "datacheck_checkpoint.json"

# ── nAChR subunits (for validation / context) ────────────────────────────────
ALL_SUBUNITS = [
    "CHRNA1", "CHRNA2", "CHRNA3", "CHRNA4", "CHRNA5",
    "CHRNA6", "CHRNA7", "CHRNA9", "CHRNA10",
    "CHRNB1", "CHRNB2", "CHRNB3", "CHRNB4",
    "CHRND", "CHRNE", "CHRNG",
]

VALID_EFFECTS = ["LOF", "GOF", "No net effect"]

# ── Rate limiting / retries ──────────────────────────────────────────────────
MAX_RETRIES = 4
RETRY_BACKOFF_FACTOR = 2
FETCH_TIMEOUT = 120               # seconds per network request
