import argparse
import sys
sys.path.insert(0, "src")

import numpy as np
import torch
import torch.nn as nn
from dataset import make_splits
from model import STGNN
from baselines import LocalOnlyGCN, unpack_local

GCN_SWEEP_GRID = [{"hidden": 64}, {"hidden": 128}, {"hidden": 256}]

STGNN_SWEEP_GRID = [{"hidden_dim": 64, "n_heads": 4}, {"hidden_dim": 64, "n_heads": 8}, {"hidden_dim": 128, "n_heads": 4}, {"hidden_dim": 128, "n_heads": 8}]


def _train_for_val_loss(model_fn, train_loader, val_loader, device, epochs=60, patience=8, lr=1e-3, is_lstm_style=False, n_local_feat=None, t_steps=None):
    model = model_fn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    crit = nn.MSELoss()
    best_val, bad = float("inf"), 0

    def fwd(batch):
        if is_lstm_style:
            xl = unpack_local(batch, n_local_feat, t_steps)
            return model(xl.permute(0, 2, 1))
        return model(batch)

    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = crit(fwd(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                vtot += crit(fwd(batch), batch.y).item()
        vtot /= max(len(val_loader), 1)
        sched.step(vtot)
        if vtot < best_val:
            best_val, bad = vtot, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_val


def select_gcn_config(train_loader, val_loader, n_local_feat, t_steps, device, search_seeds=(100, 101)):
    print(f"\n{'='*72}")
    print(f"GCN-local-only hyperparameter search: {len(GCN_SWEEP_GRID)} configs x " f"{len(search_seeds)} search seeds")
    print(f"{'='*72}")
    results = []
    for cfg in GCN_SWEEP_GRID:
        val_losses = []
        for s in search_seeds:
            torch.manual_seed(s)
            v = _train_for_val_loss(
                lambda: LocalOnlyGCN(n_local_feat, t_steps, hidden=cfg["hidden"]), train_loader, val_loader, device)
            val_losses.append(v)
        mean_val = float(np.mean(val_losses))
        results.append((cfg, mean_val))
        print(f"  hidden={cfg['hidden']:>3}  mean_val_loss={mean_val:.5f} " f"(seeds: {[f'{v:.5f}' for v in val_losses]})")
    best_cfg, best_val = min(results, key=lambda x: x[1])
    print(f"\nSelected: hidden={best_cfg['hidden']} (mean val loss={best_val:.5f})")
    print(f"{'='*72}\n")
    return best_cfg


def select_stgnn_config(train_loader, val_loader, meta, device, search_seeds=(100, 101)):
    print(f"\n{'='*72}")
    print(f"STGNN hyperparameter search: {len(STGNN_SWEEP_GRID)} configs x " f"{len(search_seeds)} search seeds")
    print(f"{'='*72}")
    results = []
    for cfg in STGNN_SWEEP_GRID:
        val_losses = []
        for s in search_seeds:
            torch.manual_seed(s)
            v = _train_for_val_loss(
                lambda: STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=cfg["hidden_dim"], n_heads=cfg["n_heads"], t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]), n_climate_feat=len(meta["climate_feat_names"])), train_loader, val_loader, device)
            val_losses.append(v)
        mean_val = float(np.mean(val_losses))
        results.append((cfg, mean_val))
        print(f"hidden={cfg['hidden_dim']:>3} heads={cfg['n_heads']}  " f"mean_val_loss={mean_val:.5f} (seeds: {[f'{v:.5f}' for v in val_losses]})")
    best_cfg, best_val = min(results, key=lambda x: x[1])
    print(f"\nSelected: hidden_dim={best_cfg['hidden_dim']} n_heads={best_cfg['n_heads']} " f"(mean val loss={best_val:.5f})")
    print(f"{'='*72}\n")
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed_real_fixed")
    ap.add_argument("--search_seeds", type=int, nargs="+", default=[100, 101], help="Kept disjoint from your final --seeds evaluation, matching the LSTM search's convention.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, _, meta = make_splits(args.data_dir, batch_size=32, seed=args.search_seeds[0], split_mode="temporal")
    n_local_feat = len(meta["local_feat_names"])
    t_steps = meta["t_steps"]

    gcn_cfg = select_gcn_config(train_loader, val_loader, n_local_feat, t_steps, device, search_seeds=tuple(args.search_seeds))
    stgnn_cfg = select_stgnn_config(train_loader, val_loader, meta, device, search_seeds=tuple(args.search_seeds))

    print(f"\n{'='*78}")
    print("SUMMARY")
    print(f"{'='*78}")
    print(f"GCN-local-only: hidden={gcn_cfg['hidden']}")
    print(f"STGNN: hidden_dim={stgnn_cfg['hidden_dim']} n_heads={stgnn_cfg['n_heads']}")

if __name__ == "__main__":
    main()
