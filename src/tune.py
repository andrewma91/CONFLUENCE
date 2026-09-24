import os
import sys
import json
import argparse
import itertools
sys.path.insert(0, "src")

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import r2_score

from dataset import make_splits
from model import STGNN

FULL_GRID = {"hidden_dim": [64, 128], "n_heads": [4, 8],"lr": [1e-3, 5e-4]}

QUICK_GRID = {"hidden_dim": [64, 128], "n_heads": [4], "lr": [1e-3]}

BASE_CONFIG ={"data_dir": "data/processed","batch_size": 32,"weight_decay": 1e-4, "epochs": 40, "patience": 8}


def train_config(cfg, train_loader, val_loader, meta, device):
    model = STGNN(f_local=meta["f_local"], f_climate = meta["f_climate"], hidden_dim =cfg["hidden_dim"], n_heads = cfg["n_heads"], t_steps = meta["t_steps"],
                  n_local_feat=len(meta["local_feat_names"]), n_climate_feat =len(meta["climate_feat_names"])).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=BASE_CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=0.5)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_r2 = 0.0
    patience = 0
    best_state = None

    for epoch in range(1, BASE_CONFIG["epochs"] + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        preds, trues, total = [], [], 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                p = model(batch)
                total += criterion(p, batch.y).item()
                preds.append(p.cpu().numpy())
                trues.append(batch.y.cpu().numpy())
        val_loss = total / len(val_loader)
        r2 = r2_score(np.concatenate(trues), np.concatenate(preds))
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_r2 = r2
            patience = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience>=BASE_CONFIG["patience"]:
            break

    model.load_state_dict(best_state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return best_val, best_r2, model, n_params, epoch

def eval_test(model, test_loader, device):
    criterion = nn.MSELoss()
    preds, trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            preds.append(model(batch).cpu().numpy())
            trues.append(batch.y.cpu().numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    rmse = float(np.sqrt(((preds-trues)**2).mean()))
    r2 = float(r2_score(trues, preds))
    return rmse, r2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3-config quick sweep")
    parser.add_argument("--data_dir", default="data/processed")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid = QUICK_GRID if args.quick else FULL_GRID

    train_loader, val_loader, test_loader, meta = make_splits(args.data_dir, batch_size=BASE_CONFIG["batch_size"])
    print()

    keys = list(grid.keys())
    combos=list(itertools.product(*[grid[k] for k in keys]))
    configs =[dict(zip(keys, combo)) for combo in combos]

    print(f"Running {len(configs)} configs  (quick={args.quick})\n")
    print(f"{'#':>2}  {'hidden':>6}  {'heads':>5}  {'lr':>6}  {'params':>7} " f"{'val_loss':>8}  {'val_R2':>6}  {'ep':>3}")
    print("─" * 60)

    results = []
    best_model = None
    best_val = float("inf")
    best_cfg = None

    for ci, cfg in enumerate(configs):
        val_loss, val_r2, model, n_params, ep = train_config(cfg,train_loader,val_loader,meta,device)
        test_rmse, test_r2 = eval_test(model, test_loader, device)
        results.append({**cfg, "val_loss": val_loss, "val_r2": val_r2, "test_rmse": test_rmse, "test_r2": test_r2, "n_params": n_params, "epochs": ep})
        print(f"{ci+1:>2}  {cfg['hidden_dim']:>6}  {cfg['n_heads']:>5}  "f"{cfg['lr']:>6.0e}  {n_params:>7,}  "f"{val_loss:>8.5f}  {val_r2:>6.3f}  {ep:>3}")

        if val_loss < best_val:
            best_val = val_loss
            best_model = model
            best_cfg = cfg

    best = min(results, key=lambda r: r["val_loss"])
    print(f"\n{'='*60}")
    print(f"Best config: hidden={best['hidden_dim']}  heads={best['n_heads']}  lr={best['lr']:.0e}")
    print(f"Val loss={best['val_loss']:.5f}  R²={best['val_r2']:.4f}")
    print(f"Test RMSE={best['test_rmse']:.4f}   R²={best['test_r2']:.4f}")
    print(f"Params: {best['n_params']:,}")
    print(f"{'='*60}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"model_state": best_model.state_dict(), "config": {**BASE_CONFIG, **best_cfg},"meta": meta, "epoch": best["epochs"], "val_loss": best_val,"sweep_results": results}, "checkpoints/best_tuned_model.pt")
    print("\nSaved -> checkpoints/best_tuned_model.pt")

    with open("checkpoints/sweep_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved -> checkpoints/sweep_results.json")


if __name__ == "__main__":
    main()
