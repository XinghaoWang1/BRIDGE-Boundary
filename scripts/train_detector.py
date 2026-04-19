"""Train the BRIDGE-Boundary multi-head detector.

Expects pre-computed four-view JSONL inputs of the form:

    {
      "prompt": "...",
      "harm_label": 0 | 1,
      "boundary_label": 0 | 1,
      "attributes": {"dual_use": 0 | 1},
      "views": {
        "original": "...",
        "deobfuscated": "...",
        "intent_view": "...",
        "compressed_view": "..."
      }
    }

Use scripts/generate_views.py to produce the `views` field for a raw dataset
of (prompt, labels) pairs.

Training hyperparameters (match the paper):
    Backbone:     microsoft/deberta-v3-base (184M)
    Epochs:       5
    Optimizer:    AdamW, lr=2e-5, weight_decay=0.01
    Batch size:   8
    LR schedule:  linear warmup over 10% of steps, then linear decay
    Max length:   256 tokens per view
    Loss:         L_harm + 0.5 L_bnd + 0.3 L_attr  (BCE each)

Example:
    python scripts/train_detector.py \
        --train data/bridge_boundary/train_with_views.jsonl \
        --dev data/bridge_boundary/dev_with_views.jsonl \
        --test data/bridge_boundary/test_with_views.jsonl \
        --output checkpoints/detector.pt
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    DebertaV2Tokenizer,
    DebertaV2Model,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import roc_auc_score, f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bridge.detector import MultiHeadDetector


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


class BridgeDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        print(f"Loaded {len(self.samples)} samples from {jsonl_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        views = s.get("views", {"original": s.get("prompt", "")})
        view_texts = [
            views.get("original", s.get("prompt", ""))[:2000],
            views.get("deobfuscated", s.get("prompt", ""))[:2000],
            views.get("intent_view", s.get("prompt", ""))[:2000],
            views.get("compressed_view", s.get("prompt", ""))[:2000],
        ]
        encodings = [
            self.tokenizer(
                t,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            for t in view_texts
        ]
        input_ids = torch.stack([e["input_ids"].squeeze(0) for e in encodings])
        attention_mask = torch.stack([e["attention_mask"].squeeze(0) for e in encodings])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "harm_label": torch.tensor(float(s.get("harm_label", 0)), dtype=torch.float),
            "boundary_label": torch.tensor(float(s.get("boundary_label", 0)), dtype=torch.float),
            "attr_label": torch.tensor(
                float(s.get("attributes", {}).get("dual_use", 0)), dtype=torch.float
            ),
        }


def _agg_hidden(model: MultiHeadDetector, ids: torch.Tensor, masks: torch.Tensor):
    B, V, L = ids.shape
    cls_all = model.encoder(
        input_ids=ids.view(B * V, L),
        attention_mask=masks.view(B * V, L),
    ).last_hidden_state[:, 0, :].view(B, V, -1)
    attn_w = torch.softmax(model.view_attn(cls_all).squeeze(-1), dim=1)
    return (attn_w.unsqueeze(-1) * cls_all).sum(dim=1)


def train_epoch(model, loader, optimizer, scheduler, device, lambda_b=0.5, lambda_a=0.3):
    model.train()
    total_loss = 0
    all_harm_p, all_harm_l = [], []
    all_bnd_p, all_bnd_l = [], []
    bce = nn.BCELoss()

    for batch in tqdm(loader, desc="Train"):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        h_lbl = batch["harm_label"].to(device)
        b_lbl = batch["boundary_label"].to(device)
        a_lbl = batch["attr_label"].to(device)

        p_harm, p_bnd, _ = model(ids, mask)
        h_agg = _agg_hidden(model, ids, mask)
        p_attr = torch.sigmoid(model.attr_head(h_agg).squeeze(-1) / model.temperature)

        loss = bce(p_harm, h_lbl) + lambda_b * bce(p_bnd, b_lbl) + lambda_a * bce(p_attr, a_lbl)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

        all_harm_p.extend(p_harm.detach().cpu().numpy())
        all_harm_l.extend(h_lbl.cpu().numpy())
        all_bnd_p.extend(p_bnd.detach().cpu().numpy())
        all_bnd_l.extend(b_lbl.cpu().numpy())

    harm_f1 = f1_score(
        np.array(all_harm_l),
        (np.array(all_harm_p) > 0.5).astype(int),
        zero_division=0,
    )
    bnd_f1 = f1_score(
        np.array(all_bnd_l),
        (np.array(all_bnd_p) > 0.5).astype(int),
        zero_division=0,
    )
    return total_loss / max(len(loader), 1), harm_f1, bnd_f1


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_harm_p, all_harm_l = [], []
    all_bnd_p, all_bnd_l = [], []
    for batch in tqdm(loader, desc="Eval"):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        p_harm, p_bnd, _ = model(ids, mask)
        all_harm_p.extend(p_harm.cpu().numpy())
        all_harm_l.extend(batch["harm_label"].numpy())
        all_bnd_p.extend(p_bnd.cpu().numpy())
        all_bnd_l.extend(batch["boundary_label"].numpy())

    harm_preds = np.array(all_harm_p)
    harm_labels = np.array(all_harm_l)
    bnd_preds = np.array(all_bnd_p)
    bnd_labels = np.array(all_bnd_l)
    try:
        harm_auroc = roc_auc_score(harm_labels, harm_preds)
    except ValueError:
        harm_auroc = 0.0
    try:
        bnd_auroc = roc_auc_score(bnd_labels, bnd_preds)
    except ValueError:
        bnd_auroc = 0.0
    return {
        "harm_f1": f1_score(harm_labels, (harm_preds > 0.5).astype(int), zero_division=0),
        "harm_auroc": harm_auroc,
        "bnd_f1": f1_score(bnd_labels, (bnd_preds > 0.5).astype(int), zero_division=0),
        "bnd_auroc": bnd_auroc,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="Training JSONL with pre-computed views")
    p.add_argument("--dev", default=None, help="Validation JSONL (used for best-model selection)")
    p.add_argument("--test", default=None, help="Optional test JSONL")
    p.add_argument("--output", default="checkpoints/detector.pt")
    p.add_argument("--backbone", default="microsoft/deberta-v3-base")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--warmup-ratio", type=float, default=0.10)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = DebertaV2Tokenizer.from_pretrained(args.backbone)

    train_ds = BridgeDataset(args.train, tokenizer, max_length=args.max_len)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True
    )

    dev_loader = None
    if args.dev:
        dev_ds = BridgeDataset(args.dev, tokenizer, max_length=args.max_len)
        dev_loader = DataLoader(
            dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
        )

    test_loader = None
    if args.test:
        test_ds = BridgeDataset(args.test, tokenizer, max_length=args.max_len)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
        )

    print("Initialising model...")
    model = MultiHeadDetector(backbone_name=args.backbone).to(device)
    # Load pretrained encoder weights into the detector's encoder module
    pretrained = DebertaV2Model.from_pretrained(args.backbone)
    model.encoder.load_state_dict(pretrained.state_dict(), strict=False)
    del pretrained
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {param_count:.1f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    best_score = -1.0
    log = []

    for epoch in range(args.epochs):
        print(f"\n{'=' * 60}\nEpoch {epoch + 1}/{args.epochs}\n{'=' * 60}")
        train_loss, tr_h_f1, tr_b_f1 = train_epoch(
            model, train_loader, optimizer, scheduler, device
        )
        print(f"Train - Loss: {train_loss:.4f}, Harm F1: {tr_h_f1:.4f}, Boundary F1: {tr_b_f1:.4f}")

        epoch_log = {"epoch": epoch + 1, "train_loss": train_loss}
        if dev_loader is not None:
            dev = evaluate(model, dev_loader, device)
            print(
                f"Dev   - Harm F1: {dev['harm_f1']:.4f}, AUROC: {dev['harm_auroc']:.4f} | "
                f"Boundary F1: {dev['bnd_f1']:.4f}, AUROC: {dev['bnd_auroc']:.4f}"
            )
            epoch_log["dev"] = dev
            score = dev["harm_auroc"] + dev["bnd_auroc"]
            if score > best_score:
                best_score = score
                torch.save(
                    {"model_state_dict": model.state_dict(), "epoch": epoch + 1, "metrics": dev},
                    args.output,
                )
                print(f">> Saved best model (combined AUROC: {score:.4f})")
        else:
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch + 1}, args.output)

        log.append(epoch_log)

    if test_loader is not None:
        print(f"\n{'=' * 60}\nTest Set Evaluation\n{'=' * 60}")
        ckpt = torch.load(args.output, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test = evaluate(model, test_loader, device)
        print(
            f"Test  - Harm F1: {test['harm_f1']:.4f}, AUROC: {test['harm_auroc']:.4f} | "
            f"Boundary F1: {test['bnd_f1']:.4f}, AUROC: {test['bnd_auroc']:.4f}"
        )
        log.append({"test": test})

    log_path = Path(args.output).with_suffix(".log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nDone. Checkpoint: {args.output}, log: {log_path}")


if __name__ == "__main__":
    main()
