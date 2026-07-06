"""
Training entry point.

Usage (after extracting a dataset into the real/fake convention via
classifier/dataset.py's extract_frames):

    python3 -m classifier.train \
        --data-root /path/to/extracted_faces \
        --architecture simple_cnn \
        --epochs 15 \
        --batch-size 32 \
        --out classifier/weights/model.pt

Runs a standard train/val split, cross-entropy loss, Adam, and saves the
best-val-accuracy checkpoint to --out. This is a real, working training
loop -- it has been smoke-tested end-to-end on a tiny synthetic dataset
in this repo's test suite (tests/test_classifier_smoke.py), it just has
no real labeled face data to learn from inside this sandbox.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from .dataset import FaceCropDataset
from .model import build_model


def train(
    data_root: str,
    out_path: str,
    architecture: str = "simple_cnn",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    val_fraction: float = 0.15,
    pretrained: bool = False,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    full_ds = FaceCropDataset(data_root)
    n_val = max(1, int(len(full_ds) * val_fraction))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(architecture, pretrained=pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    history = []
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, n_correct, n_seen = 0.0, 0, 0
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            n_correct += (logits.argmax(1) == y).sum().item()
            n_seen += x.size(0)

        train_loss = running_loss / max(1, n_seen)
        train_acc = n_correct / max(1, n_seen)

        model.eval()
        v_correct, v_seen = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                v_correct += (logits.argmax(1) == y).sum().item()
                v_seen += x.size(0)
        val_acc = v_correct / max(1, v_seen)

        elapsed = time.time() - t0
        print(f"epoch {epoch:3d}/{epochs}  train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  val_acc={val_acc:.3f}  ({elapsed:.1f}s)")
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "architecture": architecture,
                "pretrained": pretrained,
                "state_dict": model.state_dict(),
                "val_acc": val_acc,
                "epoch": epoch,
            }, out_path)

    meta_path = os.path.splitext(out_path)[0] + "_history.json"
    with open(meta_path, "w") as f:
        json.dump({"history": history, "best_val_acc": best_val_acc}, f, indent=2)

    return {"best_val_acc": best_val_acc, "checkpoint": out_path, "history_path": meta_path}


def main():
    p = argparse.ArgumentParser(description="Train the forensic-lab deepfake classifier.")
    p.add_argument("--data-root", required=True, help="Folder with real/ and fake/ subfolders of face crops.")
    p.add_argument("--architecture", default="simple_cnn", choices=["simple_cnn", "resnet18", "efficientnet_b0"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pretrained", action="store_true", help="Requires internet access to download ImageNet weights.")
    p.add_argument("--out", default="classifier/weights/model.pt")
    args = p.parse_args()

    result = train(
        data_root=args.data_root,
        out_path=args.out,
        architecture=args.architecture,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=args.pretrained,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
