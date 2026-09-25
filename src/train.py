import os
import sys
sys.path.insert(0, "src")

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import r2_score

from dataset import make_splits
from model import STGNN

CONFIG = {"data_dir": "data/processed", "batch_size": 32, "hidden_dim": 64, "n_heads": 4, "lr": 1e-3, "weight_decay": 1e-4, "epochs": 100, "patience": 10, "lr_patience": 5, "lr_factor": 0.5, "checkpoint": "checkpoints/best_model.pt"}

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred, batch.y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total, preds, trues = 0.0, [], []
    for batch in loader:
        batch = batch.to(device)
        p = model(batch)
        total += criterion(p, batch.y).item()
        preds.append(p.cpu().numpy())
        trues.append(batch.y.cpu().numpy())

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    rmse = float(np.sqrt(((preds-trues) ** 2).mean()))
    mae = float(np.abs(preds-trues).mean())
    r2 = float(r2_score(trues, preds))
    return total / len(loader), rmse, mae, r2

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    os.makedirs(os.path.dirname(CONFIG["checkpoint"]), exist_ok=True)

    train_loader, val_loader, test_loader, meta = make_splits(CONFIG["data_dir"], batch_size=CONFIG["batch_size"])
    print()

    model = STGNN(f_local = meta["f_local"], f_climate = meta["f_climate"], hidden_dim = CONFIG["hidden_dim"], n_heads = CONFIG["n_heads"], t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"])).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    optimizer = torch.optim.Adam(model.parameters(),lr = CONFIG["lr"], weight_decay = CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience = CONFIG["lr_patience"], factor = CONFIG["lr_factor"])
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_count = 0

    print(f"{'Epoch':>5}  {'Train':>8}  {'Val':>8}  {'RMSE':>7}  {'R2':>6}")
    print("-" * 42)

    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, rmse, mae, r2 = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "val_loss": val_loss, "config": CONFIG, "meta": meta}, CONFIG["checkpoint"])
            tag = "  *"
        else:
            patience_count += 1

        print(f"{epoch:>5}  {train_loss:>8.4f}  {val_loss:>8.4f}  {rmse:>7.4f}  {r2:>6.3f}{tag}")

        if patience_count >= CONFIG["patience"]:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    ckpt = torch.load(CONFIG["checkpoint"], weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    _, test_rmse, test_mae, test_r2 = evaluate(model, test_loader, criterion, device)

    print(f"\n{'='*42}")
    print(f"Best checkpoint: epoch {ckpt['epoch']}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test R2: {test_r2:.3f}")
    print(f"{'='*42}")


if __name__ == "__main__":
    main()
