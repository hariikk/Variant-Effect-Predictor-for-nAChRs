"""
Ollama-based verification: for a paper's full text and a batch of recorded
variants, ask qwen2.5:7b to flag each variant as correct / single-vs-multi /
position-or-effect mismatch.

Uses the Ollama HTTP API directly (no wrapper), with JSON-constrained output so
the response is machine-parseable. Truncates the paper to OLLAMA_MAX_CHARS.
"""

import json
import re

import requests

import config


def _build_prompt(variants: list[dict], paper_text: str) -> str:
    lines = []
    for v in variants:
        lines.append(
            f"{v['id']}: species={v['species']} subunit={v['subunit']} "
            f"mutation={v['wt']}{v['position']}{v['mt']} effect={v['effect']}"
        )
    variant_block = "\n".join(lines)

    prompt = (
        "You are auditing curated mutation data for nicotinic acetylcholine "
        "receptor (nAChR) genes against a research paper.\n\n"
        "SUBUNIT NAMING — papers use Greek letters that map to gene symbols; "
        "treat them as THE SAME gene, never a mismatch: "
        "alpha1/α1/α = CHRNA1, alpha2/α2 = CHRNA2, alpha3/α3 = CHRNA3, "
        "alpha4/α4 = CHRNA4, alpha5/α5 = CHRNA5, alpha6/α6 = CHRNA6, "
        "alpha7/α7 = CHRNA7, alpha9/α9 = CHRNA9, alpha10/α10 = CHRNA10, "
        "beta1/β1 = CHRNB1, beta2/β2 = CHRNB2, beta3/β3 = CHRNB3, "
        "beta4/β4 = CHRNB4, delta/δ = CHRND, epsilon/ε = CHRNE, "
        "gamma/γ = CHRNG.\n\n"
        "Below is the full text of the paper, then a list of variants we "
        "recorded as coming from it. For EACH variant, determine whether our "
        "recording is correct by reading the paper carefully:\n\n"
        "1. \"single_or_multi\": \"single\" if the paper studies this variant "
        "as a single point mutation; \"multi\" if it is a double/triple/"
        "compound mutant (co-mutated or co-expressed with other mutations in "
        "the same construct, e.g. \"S248F+L251T\" or \"L247T in the X "
        "background\").\n"
        "2. \"mutation_correct\": true if the paper reports the same subunit "
        "(ignoring Greek/gene-symbol naming) AND the same residue position AND "
        "the same amino-acid change; false otherwise. If the paper reports a "
        "different residue number, or a nucleotide position instead of an "
        "amino-acid position, mark false.\n"
        "3. \"effect_correct\": true if the paper's reported functional effect "
        "matches the recorded effect. Match case-insensitively and IGNORE "
        "parenthetical glosses — \"LOF\", \"loss-of-function\" and \"LOF "
        "(loss-of-function)\" all mean LOF; \"no net effect\" = \"No net "
        "effect\" = \"no change\". GOF = gain-of-function = increased "
        "function/sensitivity; LOF = loss-of-function = reduced function/"
        "nonfunctional.\n"
        "4. \"actual\": a short note of what the paper actually reports "
        "(the real mutation, its effect, and whether it is a double/triple "
        "mutant).\n\n"
        f"RECORDED VARIANTS:\n{variant_block}\n\n"
        f"PAPER TEXT:\n{paper_text}\n\n"
        "Output ONE JSON object mapping each variant id to its verdict. "
        'Example: {"V1": {"single_or_multi": "single", "mutation_correct": '
        'true, "effect_correct": true, "actual": "S248F single mutant, LOF"}}'
    )
    return prompt


def _extract_json(text: str) -> dict | None:
    """Pull the first {...} JSON object out of the model's reply."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def check_variants(variants: list[dict], paper_text: str) -> dict:
    """Verify a batch of variants against one paper's text.

    Returns a dict {variant_id: verdict_dict}. On failure, returns {id: {"error": ...}}.
    """
    if not paper_text:
        return {v["id"]: {"error": "no paper text"} for v in variants}

    text = paper_text[: config.OLLAMA_MAX_CHARS]
    prompt = _build_prompt(variants, text)

    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "num_ctx": config.OLLAMA_NUM_CTX,
            "num_predict": config.OLLAMA_NUM_PREDICT,
            "temperature": 0.0,
        },
    }

    for attempt in range(config.MAX_RETRIES):
        try:
            resp = requests.post(
                f"{config.OLLAMA_URL}/api/generate",
                json=payload,
                timeout=config.OLLAMA_TIMEOUT,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            parsed = _extract_json(raw)
            if parsed is not None:
                # normalise: ensure every variant id has a verdict
                out = {}
                for v in variants:
                    out[v["id"]] = parsed.get(v["id"], {"error": "no verdict returned"})
                return out
        except Exception as e:
            if attempt == config.MAX_RETRIES - 1:
                return {v["id"]: {"error": f"ollama: {e}"} for v in variants}
    return {v["id"]: {"error": "unparseable response"} for v in variants}
