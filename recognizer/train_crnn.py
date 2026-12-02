import argparse
from pathlib import Path

import editdistance
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from crnn import CRNN, decode_greedy
from dataset import PlateDataset, SyntheticDataset, collate

ROOT = Path(__file__).resolve().parent.parent


def evaluate(model, loader, device):
    """Returns (CER, exact-match accuracy)."""
    model.eval()
    dist = total = exact = n = 0
    with torch.no_grad():
        for imgs, _, _, texts in loader:
            preds = decode_greedy(model(imgs.to(device)).cpu())
            for p, t in zip(preds, texts):
                dist += editdistance.eval(p, t)
                total += len(t)
                exact += int(p == t)
                n += 1
    return dist / max(total, 1), exact / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="train on fake plates (pipeline test)")
    ap.add_argument("--data", default=str(ROOT / "data" / "recognizer"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(ROOT / "weights" / "crnn_best.pt"))
    ap.add_argument("--init", default=None, help="start from these weights")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    if args.synthetic:
        train_ds = SyntheticDataset(6000, augment=True)
        val_ds = SyntheticDataset(500, augment=False, seed=123)
    else:
        train_ds = PlateDataset(args.data, "train", augment=True)
        val_ds = PlateDataset(args.data, "val", augment=False)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, args.batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, args.batch, shuffle=False, collate_fn=collate)

    model = CRNN().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for imgs, targets, target_lens, _ in train_loader:
            log_probs = model(imgs.to(device))            # (T, B, C)
            T, B, _ = log_probs.shape
            input_lens = torch.full((B,), T, dtype=torch.long)
            loss = criterion(log_probs, targets, input_lens, target_lens)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item()

        cer, acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:02d}  loss {running / len(train_loader):.3f}  "
              f"val CER {cer * 100:.1f}%  exact {acc * 100:.1f}%")
        if cer < best_cer:
            best_cer = cer
            torch.save(model.state_dict(), args.out)
            print("  saved best ->", args.out)

    print(f"best val CER: {best_cer * 100:.1f}%")


if __name__ == "__main__":
    main()