import os, sys, json, argparse
sys.path.insert(0, "src")

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import r2_score

from dataset import make_splits
from model_v2 import STGNNv2

CONFIG = {"data_dir": "data/processed", "batch_size": 32, "hidden_dim": 32, "n_heads": 4, "epochs": 150, "patience": 20, "warmup_epochs":5, "lr": 5e-4, "min_lr": 1e-5, "weight_decay": 5e-3, "checkpoint": "checkpoints/best_model_v2.pt", "history": "checkpoints/train_v2_history.json"}

class GaussianNLLLoss(nn.Module):
    def forward(self, mean, log_var, target):
        var = torch.exp(log_var)
        return (0.5 * (log_var + (mean-target).pow(2) / var)).mean()


def get_lr(epoch, warmup_epochs, total_epochs, lr, min_lr):
    if epoch < warmup_epochs:
        return lr * (epoch+1) / warmup_epochs
    progress = (epoch-warmup_epochs) / max(1, total_epochs-warmup_epochs)
    cosine = 0.5*(1+np.cos(np.pi*progress))
    return min_lr+(lr-min_lr) *cosine


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total, total_norm = 0.0, 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        mean, log_var = model(batch)
        loss = criterion(mean, log_var, batch.y)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()
        total += loss.item()
        total_norm += norm
    return total/len(loader), total_norm/len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total, preds, trues, stds = 0.0, [], [], []
    for batch in loader:
        batch = batch.to(device)
        mean, log_var = model(batch)
        total += criterion(mean, log_var, batch.y).item()
        preds.append(mean.cpu().numpy())
        trues.append(batch.y.cpu().numpy())
        stds.append(torch.exp(0.5 * log_var).cpu().numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    stds = np.concatenate(stds)
    rmse = float(np.sqrt(((preds - trues)**2).mean()))
    mae = float(np.abs(preds - trues).mean())
    r2 = float(r2_score(trues, preds))
    coverage = float(np.mean(np.abs(preds - trues) <= 1.96 * stds))
    return total/len(loader), rmse, mae, r2, coverage

def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    os.makedirs(os.path.dirname(cfg["checkpoint"]), exist_ok=True)

    train_loader, val_loader, test_loader, meta = make_splits(cfg["data_dir"], batch_size=cfg["batch_size"])
    print()

    model = STGNNv2(f_local = meta["f_local"], f_climate = meta["f_climate"], hidden_dim = cfg["hidden_dim"], n_heads = cfg["n_heads"], t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]), probabilistic = True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = GaussianNLLLoss()

    best_rmse = float("inf")
    patience = 0
    history = {"train_loss":[], "val_loss":[], "val_rmse":[],"val_r2":[], "val_coverage":[], "grad_norm":[], "lr":[]}

    print(f"{'Ep':>3}  {'TrLoss':>8}  {'VaLoss':>8}  {'RMSE':>6}  " f"{'R2':>6}  {'Cov95%':>7}  {'LR':>8}")
    print("─" * 62)

    for epoch in range(1, cfg["epochs"] + 1):
        lr = get_lr(epoch - 1, cfg["warmup_epochs"],cfg["epochs"], cfg["lr"], cfg["min_lr"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        tr_loss, grad_norm = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, rmse, mae, r2, cov = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_rmse"].append(rmse)
        history["val_r2"].append(r2)
        history["val_coverage"].append(cov)
        history["grad_norm"].append(grad_norm)
        history["lr"].append(lr)

        tag = ""
        if rmse < best_rmse:
            best_rmse = rmse
            patience = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "val_rmse": rmse, "val_r2": r2, "config": cfg, "meta": meta}, cfg["checkpoint"])
            tag = "✓"
        else:
            patience += 1

        print(f"{epoch:>3}  {tr_loss:>8.4f}  {va_loss:>8.4f}  " f"{rmse:>6.4f}  {r2:>6.3f}  {cov:>7.3f}  {lr:>8.6f}{tag}")

        if patience >= cfg["patience"]:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    with open(cfg["history"], "w") as f:
        json.dump(history, f, indent=2)

    ckpt = torch.load(cfg["checkpoint"], weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    _, test_rmse, test_mae, test_r2, test_cov = evaluate(
        model, test_loader, criterion, device)

    print(f"\n{'='*62}")
    print(f"Best checkpoint: epoch {ckpt['epoch']}")
    print(f"Test RMSE: {test_rmse:.4f} (v1 baseline: ~0.036)")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test R²: {test_r2:.4f}(v 1 baseline: ~0.975)")
    print(f"Coverage 95%: {test_cov:.3f}ideal: 0.950)")
    print(f"Parameters: {n_params:,}")
    print(f"{'='*62}")
    print(f"\nSaved -> {cfg['checkpoint']}")
    print(f"History -> {cfg['history']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--hidden_dim", type=int, default=CONFIG["hidden_dim"])
    parser.add_argument("--data_dir", default=CONFIG["data_dir"])
    args = parser.parse_args()
    cfg = {**CONFIG, "epochs": args.epochs, "hidden_dim": args.hidden_dim, "data_dir": args.data_dir}
    main(cfg)
