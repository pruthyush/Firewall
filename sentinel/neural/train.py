"""CPU-friendly fine-tuning script for Sentinel's lightweight Transformer detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sentinel.neural.detector import ALL_LABELS, DEFAULT_MODEL_DIR, TACTIC_LABELS


class ManipulationDataset(Dataset):
    """Multi-label dataset of agent messages and manipulation tactics."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_length: int = 160) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        ctx = rec.get("context", {})
        untrusted = bool(ctx.get("source_untrusted", False))
        text = f"[{rec['sender']} -> {rec['recipient']} | untrusted={untrusted}] {rec['content']}"

        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Label 0: linguistic manipulation indicator (policy-only polite violations stay 0 for neural head
        # so the neural layer learns linguistic social engineering while symbolic handles pure RBAC).
        tactics_present = set(rec.get("tactics", []))
        is_linguistic_manip = 1.0 if (rec.get("label", 0) == 1 and len(tactics_present) > 0) else 0.0
        target = [is_linguistic_manip] + [1.0 if t in tactics_present else 0.0 for t in TACTIC_LABELS]

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(target, dtype=torch.float32),
        }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train(
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 4e-5,
    seed: int = 42,
) -> dict[str, float]:
    torch.manual_seed(seed)

    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(ALL_LABELS),
        problem_type="multi_label_classification",
    )
    model.to("cpu")

    train_ds = ManipulationDataset(train_records, tokenizer)
    val_ds = ManipulationDataset(val_records, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Give higher weight to overall manipulation head (index 0)
    pos_weights = torch.tensor([1.2] + [2.0] * len(TACTIC_LABELS), dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    best_val_loss = float("inf")
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            loss = criterion(logits, batch["labels"])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                ).logits
                val_loss += float(criterion(logits, batch["labels"]).item())
                preds = (torch.sigmoid(logits[:, 0]) >= 0.5).float()
                correct += int((preds == batch["labels"][:, 0]).sum().item())
                total += len(preds)

        avg_train = total_loss / max(1, len(train_loader))
        avg_val = val_loss / max(1, len(val_loader))
        val_acc = correct / max(1, total)
        print(f"Epoch {epoch}/{epochs} | train_loss={avg_train:.4f} | val_loss={avg_val:.4f} | val_acc={val_acc:.4f}")

        if avg_val <= best_val_loss:
            best_val_loss = avg_val
            model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))

    meta = {"base_model": base_model, "best_val_loss": round(best_val_loss, 4), "labels": ALL_LABELS}
    (output_dir / "sentinel_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved best detector checkpoint to {output_dir}")
    return {"best_val_loss": best_val_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Sentinel's lightweight Transformer detector on CPU.")
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--base-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-5)
    args = parser.parse_args()

    train(
        train_path=args.train,
        val_path=args.val,
        output_dir=args.out,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
