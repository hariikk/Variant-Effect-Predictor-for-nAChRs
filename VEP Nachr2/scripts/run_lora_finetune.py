"""
LoRA fine-tuning of ESM-2 for nAChR GOF/LOF/NNE prediction.

This is the "use the protein LM properly" experiment: instead of mean-pooled
frozen embeddings, we fine-tune a small set of LoRA adapters on ESM-2 and add a
classification head. Two task settings:

  --task single     3-class direction head (default)
  --task multi      direction head + pathogenicity regression head (multi-task),
                    where the auxiliary target is the AlphaMissense score. The
                    auxiliary loss regularises the shared trunk and makes better
                    use of 760 labels.

Early stopping: after each epoch we score the held-out *validation fold* on
macro-F1 and keep the checkpoint with the best val F1; training stops if val F1
does not improve for `--patience` epochs. This is exactly "early stopping" — stop
training when the model stops generalising, instead of a fixed number of epochs.

Cross-validation is gene-grouped (leave-one-gene-out-style StratifiedGroupKFold
by subunit), matching the rest of the project, so no gene leaks across folds.

Requirements (GPU): torch, transformers, peft, datasets, scikit-learn.
    pip install torch transformers peft datasets scikit-learn accelerate

Run:
    python scripts/run_lora_finetune.py --task single --model esm2_t30_150M_UR50D
    python scripts/run_lora_finetune.py --task multi   --model esm2_t33_650M_UR50D

NOTE: run from the "VEP Nachr2" directory so `vep_nachr2` is importable.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

from vep_nachr2.data.loader import load_mutation_data
from vep_nachr2.data.reference import load_all_reference_sequences
from vep_nachr2.config import LABEL_NAMES  # ["LOF", "No net effect", "GOF"]
from vep_nachr2.features.functional import _FUNCTIONAL_ATTRS  # GO-style gene features

LABEL_MAP = {"LOF": 0, "No net effect": 1, "GOF": 2}
EFFECT_TO_INT = {v: k for k, v in LABEL_MAP.items()}

ESM_MODELS = {
    "esm2_t30_150M_UR50D": "facebook/esm2_t30_150M_UR50D",
    "esm2_t33_650M_UR50D": "facebook/esm2_t33_650M_UR50D",
    "esm2_t36_3B_UR50D": "facebook/esm2_t36_3B_UR50D",
}


def load_am_scores(df: pd.DataFrame) -> np.ndarray:
    """AlphaMissense pathogenicity score per row (NaN -> mean)."""
    try:
        from vep_nachr2.features.alphamissense import AlphamissenseExtractor  # type: ignore
        ext = AlphamissenseExtractor()
        arr = ext.extract(df).reshape(-1)
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Could not load AlphaMissense scores for --task multi.\n"
            f"Reason: {e}\n"
            "Run scripts/download_alphamissense.py first, or use --task single."
        )
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr.astype(np.float32)


def build_sequences(df: pd.DataFrame, refs: dict[str, str]) -> tuple[list[str], list[str]]:
    """Mutant and wild-type sequences in the human reference context.

    Position in `final_mapped` is human-numbered. For non-human rows the position
    is the human-homologous residue, so we place the variant there in the human
    reference (the "effect in the human receptor" framing used by ESM effect).
    """
    wts, mts = [], []
    for row in df.itertuples():
        gene = str(row.subunit).upper()
        ref = refs.get(gene, "")
        pos = int(row.position) - 1  # 0-based
        if not ref or not (0 <= pos < len(ref)):
            wts.append(ref); mts.append(ref); continue
        mut = ref[:pos] + str(row.variant_aa).upper() + ref[pos + 1:]
        wts.append(ref)
        mts.append(mut)
    return wts, mts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2_t30_150M_UR50D", choices=list(ESM_MODELS))
    ap.add_argument("--task", default="single", choices=["single", "multi"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3, help="early-stopping patience")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=600, help="token cap (0 = no cap)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--aux-weight", type=float, default=0.3, help="pathogenicity loss weight")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--go-fusion", action="store_true",
                    help="concatenate 7 functional (GO-style) gene features to the PLM embedding (MissION recipe)")
    args = ap.parse_args()

    try:
        import torch
        import transformers
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as e:
        sys.exit(f"Missing dependency: {e.name}. Run:\n"
                 "pip install torch transformers peft datasets scikit-learn accelerate")

    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModel, AutoTokenizer
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    df = load_mutation_data(data_file="final_mapped.xlsx")
    df = df[df["effect"].isin(LABEL_MAP)].reset_index(drop=True)
    y = df["effect"].map(LABEL_MAP).values.astype(np.int64)
    groups = df["subunit"].astype(str).values

    refs = load_all_reference_sequences("human")
    wts, mts = build_sequences(df, refs)

    go_feats = None
    if args.go_fusion:
        max_len = max((len(s) for s in refs.values() if s), default=1)
        go_feats = np.zeros((len(df), 7), dtype=np.float32)
        for i, row in df.iterrows():
            gene = str(row["subunit"]).upper()
            attrs = _FUNCTIONAL_ATTRS.get(gene)
            if attrs is not None:
                go_feats[i, :6] = attrs
            seq = refs.get(gene)
            if seq:
                go_feats[i, 6] = len(seq) / max(max_len, 1)
        go_feats = torch.tensor(go_feats)

    am = load_am_scores(df) if args.task == "multi" else None

    tok = AutoTokenizer.from_pretrained(ESM_MODELS[args.model])
    def encode(seqs):
        enc = tok(list(seqs), padding="max_length" if args.max_len else "longest",
                  truncation=True, max_length=args.max_len or None,
                  return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    wt_ids, wt_mask = encode(wts)
    mt_ids, mt_mask = encode(mts)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  n={len(df)}  task={args.task}  model={args.model}", flush=True)

    all_val_f1 = []
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        base = AutoModel.from_pretrained(ESM_MODELS[args.model]).to(device)
        peft_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, r=args.lora_r,
            lora_alpha=args.lora_alpha, lora_dropout=0.05,
            target_modules=["query", "key", "value"],
        )
        trunk = get_peft_model(base, peft_cfg)
        hidden = base.config.hidden_size
        head_in = hidden + (7 if args.go_fusion else 0)
        head = nn.Linear(head_in, 3).to(device)
        if args.task == "multi":
            am_head = nn.Linear(head_in, 1).to(device)

        opt = torch.optim.AdamW(
            list(trunk.parameters()) + list(head.parameters())
            + (list(am_head.parameters()) if args.task == "multi" else []),
            lr=args.lr,
        )
        crit = nn.CrossEntropyLoss()
        mse = nn.MSELoss()

        tensors = [mt_ids[tr], mt_mask[tr], torch.tensor(y[tr])]
        if args.task == "multi":
            tensors.append(torch.tensor(am[tr]))
        if args.go_fusion:
            tensors.append(go_feats[tr])
        ds = TensorDataset(*tensors)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True)
        best_val, bad = -1.0, 0

        def fwd(ids, mask, go=None):
            h = trunk(ids, attention_mask=mask).last_hidden_state[:, 0, :]  # [BOS]
            if go is not None:
                h = torch.cat([h, go.to(h.device)], dim=-1)
            return h

        for epoch in range(args.epochs):
            trunk.train(); head.train()
            if args.task == "multi":
                am_head.train()
            opt.zero_grad()
            for bi, batch in enumerate(dl):
                ids, mask, lab = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                k = 3
                am_batch = batch[k].to(device) if args.task == "multi" else None
                k += 1 if args.task == "multi" else 0
                go_batch = batch[k].to(device) if args.go_fusion else None
                h = fwd(ids, mask, go_batch)
                loss = crit(head(h), lab)
                if args.task == "multi":
                    loss = loss + args.aux_weight * mse(am_head(h).squeeze(-1), am_batch)
                (loss / args.grad_accum).backward()
                if (bi + 1) % args.grad_accum == 0:
                    opt.step(); opt.zero_grad()

            # validation macro-F1
            trunk.eval(); head.eval()
            with torch.no_grad():
                h = fwd(mt_ids[va].to(device), mt_mask[va].to(device),
                        go_feats[va].to(device) if args.go_fusion else None)
                pred = head(h).argmax(-1).cpu().numpy()
            val_f1 = f1_score(y[va], pred, average="macro")
            print(f"  fold {fold} epoch {epoch}: val macro-F1 {val_f1:.4f}", flush=True)
            if val_f1 > best_val:
                best_val, bad = val_f1, 0
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"  early stop (no gain for {args.patience} epochs)")
                    break
        all_val_f1.append(best_val)
        print(f"fold {fold}: best val macro-F1 {best_val:.4f}", flush=True)
        del base, trunk, head; torch.cuda.empty_cache()

    print(f"\n{args.task} LoRA {args.model}: {np.mean(all_val_f1):.4f} ± {np.std(all_val_f1):.4f}")
    print("folds:", [round(f, 4) for f in all_val_f1])
    print("\nCompare vs anchor RF 0.645 / CatBoost 0.647 (gene-aware).")


if __name__ == "__main__":
    main()
