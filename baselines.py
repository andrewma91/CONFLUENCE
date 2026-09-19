import argparse
import os
import sys
sys.path.insert(0, "src")
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from dataset import make_splits
from model import STGNN
NDVI_FEAT_IDX = 2

def unpack_local(batch, n_local_feat, t_steps):
    N = batch.x.shape[0]
    return batch.x.view(N, n_local_feat, t_steps)
  
def metrics(preds, trues):
    preds, trues = np.asarray(preds), np.asarray(trues)
    rmse = float(np.sqrt(((preds - trues) ** 2).mean()))
    mae = float(np.abs(preds - trues).mean())
    r2 = float(r2_score(trues, preds))
    return rmse, mae, r2

def run_persistence(test_loader, n_local_feat, t_steps):
    raise NotImplementedError 
  
def fit_ndvi_rescale(train_loader, n_local_feat, t_steps):
    xs, ys = [], []
    for batch in train_loader:
        xl = unpack_local(batch, n_local_feat, t_steps)
        xs.append(xl[:, NDVI_FEAT_IDX, -1].numpy())
        ys.append(batch.y.numpy())
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)

def run_persistence_fitted(train_loader, test_loader, n_local_feat, t_steps):
    a, b = fit_ndvi_rescale(train_loader, n_local_feat, t_steps)
    preds, trues = [], []
    for batch in test_loader:
        xl = unpack_local(batch, n_local_feat, t_steps)
        preds.append(a * xl[:, NDVI_FEAT_IDX, -1].numpy() + b)
        trues.append(batch.y.numpy())
    return metrics(np.concatenate(preds), np.concatenate(trues))

def run_climatology(train_loader, test_loader):
    sums, counts = None, None
    for batch in train_loader:
        y = batch.y.numpy()
        B = batch.num_graphs
        n_local = y.shape[0] // B
        y = y.reshape(B, n_local)
        if sums is None:
            sums, counts = np.zeros(n_local), 0
        sums += y.sum(axis=0)
        counts += B
    node_mean = sums/counts

    preds, trues = [], []
    for batch in test_loader:
        B = batch.num_graphs
        n_local = batch.y.shape[0] // B
        preds.append(np.tile(node_mean, B))
        trues.append(batch.y.numpy())
    return metrics(np.concatenate(preds), np.concatenate(trues))

class LSTMBaseline(nn.Module):
    def __init__(self, n_local_feat, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_local_feat, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_seq):
        out, _ = self.lstm(x_seq)
        return self.head(out[:, -1]).squeeze(-1)
      
LSTM_SWEEP_GRID = [
    {"hidden": 64, "layers": 1, "dropout": 0.0}, {"hidden": 128, "layers": 1, "dropout": 0.0}, {"hidden": 256, "layers": 1, "dropout": 0.0},
  {"hidden": 64, "layers": 2, "dropout": 0.1}, {"hidden": 128, "layers": 2, "dropout": 0.1}, {"hidden": 256, "layers": 2, "dropout": 0.1},
]


def select_lstm_config(train_loader, val_loader, n_local_feat, t_steps, device, search_seeds=(100, 101), epochs=60, patience=8):
    print(f"\n{'='*72}")
    print(f"LSTM hyperparameter search: {len(LSTM_SWEEP_GRID)} configs x " f"{len(search_seeds)} search seeds")
    print(f"{'='*72}")
    results = []
    for cfg in LSTM_SWEEP_GRID:
        val_losses = []
        for s in search_seeds:
            torch.manual_seed(s)
            model = LSTMBaseline(n_local_feat, **cfg)
            model = model.to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
            crit = nn.MSELoss()
            best_val, bad = float("inf"), 0

            def fwd(batch):
                xl = unpack_local(batch, n_local_feat, t_steps)
                return model(xl.permute(0, 2, 1))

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
            val_losses.append(best_val)

        mean_val = float(np.mean(val_losses))
        results.append((cfg, mean_val))
        print(f"  hidden={cfg['hidden']:>3} layers={cfg['layers']} " f"dropout={cfg['dropout']:.1f}  mean_val_loss={mean_val:.5f} " f"(seeds: {[f'{v:.5f}' for v in val_losses]})")

    best_cfg, best_val = min(results, key=lambda x: x[1])
    print(f"\nSelected: hidden={best_cfg['hidden']} layers={best_cfg['layers']} " f"dropout={best_cfg['dropout']} (mean val loss={best_val:.5f})")
    print(f"{'='*72}\n")
    return best_cfg

class LocalOnlyGCN(nn.Module):
    def __init__(self, n_local_feat, t_steps, hidden=128):
        super().__init__()
        from model import TemporalEncoder, GNNEncoder
        self.temporal = TemporalEncoder(n_local_feat, t_steps, hidden)
        self.gnn = GNNEncoder(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, batch):
        h = self.temporal(batch.x)
        h = self.gnn(h, batch.edge_index)
        return self.mlp(h).squeeze(-1)


def train_torch_baseline(model, train_loader, val_loader, test_loader, device, n_local_feat, t_steps, is_lstm, epochs=100, patience=10, lr=1e-3):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    crit = nn.MSELoss()
    best_val, best_state, bad = float("inf"), None, 0

    def forward(batch):
        if is_lstm:
            xl = unpack_local(batch, n_local_feat, t_steps)
            return model(xl.permute(0, 2, 1))
        return model(batch)

    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = crit(forward(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                vtot += crit(forward(batch), batch.y).item()
        vtot /= max(len(val_loader), 1)
        sched.step(vtot)
        if vtot < best_val:
            best_val, bad = vtot, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            preds.append(forward(batch).cpu().numpy())
            trues.append(batch.y.cpu().numpy())
    n_params = sum(p.numel() for p in model.parameters())
    return metrics(np.concatenate(preds), np.concatenate(trues)) + (n_params)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed_real_img")
    ap.add_argument("--hidden_dim_gcn", type=int, default=128, help="hidden size for LocalOnlyGCN (sweep-selected: 256)")
    ap.add_argument("--hidden_dim_stgnn", type=int, default=128, help="hidden size for STGNN (sweep-selected: 128)")
    ap.add_argument("--n_heads_stgnn", type=int, default=4, help="attention heads for STGNN (sweep-selected: 8)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Run multiple seeds")
    ap.add_argument("--skip_lstm_search", action="store_true", help="Skip the LSTM hyperparameter search and use fixed defaults ")
    ap.add_argument("--lstm_search_seeds", type=int, nargs="+", default=[100, 101], help="Seeds used ONLY for LSTM hyperparameter search. Keep disjoint from --seeds")
    args = ap.parse_args()

    if args.seeds:
        return run_multiseed(args)
    return run_single(args, args.seed)

def run_multiseed(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Running {len(args.seeds)} seeds: {args.seeds}\n")

    lstm_cfg = {"hidden": 128, "layers": 2, "dropout": 0.1}
    if not args.skip_lstm_search:
        train_loader, val_loader, _, meta = make_splits(
            args.data_dir, batch_size=32, seed=args.seeds[0], split_mode="temporal")
        lstm_cfg = select_lstm_config(train_loader, val_loader, len(meta["local_feat_names"]), meta["t_steps"], device, search_seeds=tuple(args.lstm_search_seeds))
    else:
        print("Skipping LSTM search (--skip_lstm_search); using defaults " f"{lstm_cfg}\n")

    collected = {}
    for s in args.seeds:
        print(f"\n{'#'*72}\n {s}\n{'#'*72}")
        rows = run_single(args, s, quiet=True, lstm_cfg=lstm_cfg)
        for name, rmse, mae, r2, p in rows:
            collected.setdefault(name, {"rmse": [], "mae": [], "r2": [], "params": p})
            collected[name]["rmse"].append(rmse)
            collected[name]["mae"].append(mae)
            collected[name]["r2"].append(r2)
        for name, rmse, mae, r2, p in rows:
            print(f" {name:<26} RMSE={rmse:.4f}  R2={r2:.3f}")

    print(f"\n{'='*78}")
    print(f"MULTI-SEED SUMMARY - {len(args.seeds)} seeds, real data, temporal split")
    if not args.skip_lstm_search:
        print(f"LSTM config (selected by val loss, seeds {args.lstm_search_seeds}): " f"hidden={lstm_cfg['hidden']} layers={lstm_cfg['layers']} " f"dropout={lstm_cfg['dropout']}")
    print(f"{'='*78}")
    print(f"{'Model':<26}{'RMSE (mean+/-std)':>24}{'R2 (mean+/-std)':>22}")
    print("-" * 78)
    for name, d in collected.items():
        rm, rs = np.mean(d["rmse"]), np.std(d["rmse"])
        r2m, r2s = np.mean(d["r2"]), np.std(d["r2"])
        print(f"{name:<26}{rm:>14.4f} +/-{rs:<7.4f}{r2m:>13.3f} +/-{r2s:<7.3f}")
    print("-" * 78)

    names = list(collected.keys())
    best = min(names, key=lambda n: np.mean(collected[n]["rmse"]))
    print(f"\nLowest mean RMSE: {best}")

    if "ST-GNN (full)" in collected and best != "ST-GNN (full)":
        b, g = collected[best], collected["ST-GNN (full)"]
        gap = np.mean(g["rmse"]) - np.mean(b["rmse"])
        pooled = np.sqrt(np.var(b["rmse"]) + np.var(g["rmse"])) + 1e-12
        print(f"Gap to ST-GNN: {gap:+.4f} RMSE  ({gap/pooled:.2f} pooled std)")
        if abs(gap) < pooled:
            print("=> Gap is SMALLER than seed noise.")
        else:
            print("=> Gap EXCEEDS seed noise.")
    return collected
    
def run_single(args, seed, quiet=False, lstm_cfg=None):
    lstm_cfg = lstm_cfg or {"hidden": 128, "layers": 2, "dropout": 0.1}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not quiet:
        print(f"Device: {device}\n")
    torch.manual_seed(seed)

    train_loader, val_loader, test_loader, meta = make_splits(args.data_dir, batch_size=32, seed=seed, split_mode="temporal")
    n_local_feat = len(meta["local_feat_names"])
    t_steps = meta["t_steps"]
    if not quiet:
        print()
    rows = []
    
    r = run_persistence_fitted(train_loader, test_loader, n_local_feat, t_steps)
    rows.append(("Persistence (last NDVI)", *r, 0))
    if not quiet:
        print(f"Persistence RMSE={r[0]:.4f} MAE={r[1]:.4f} R2={r[2]:.3f}")

    r = run_climatology(train_loader, test_loader)
    rows.append(("Per-node train mean", *r, 0))
    if not quiet:
        print(f"Node-mean RMSE={r[0]:.4f} MAE={r[1]:.4f} R2={r[2]:.3f}")

    if not quiet:
        print(f"\nTraining LSTM baseline (hidden={lstm_cfg['hidden']} " f"layers={lstm_cfg['layers']} dropout={lstm_cfg['dropout']})...")
    torch.manual_seed(seed)	
    r = train_torch_baseline(LSTMBaseline(n_local_feat, **lstm_cfg), train_loader, val_loader, test_loader, device, n_local_feat, t_steps, True)
    rows.append(("LSTM (no graph, tuned)", *r))
    if not quiet:
        print(f"LSTM RMSE={r[0]:.4f} MAE={r[1]:.4f} R2={r[2]:.3f} params={r[3]:,}")

    if not quiet:
        print("\nTraining local only GCN...")
    torch.manual_seed(seed)
    r = train_torch_baseline(LocalOnlyGCN(n_local_feat, t_steps, args.hidden_dim_gcn), train_loader, val_loader, test_loader, device, n_local_feat, t_steps, False)
    rows.append(("GCN local-only", *r))
    if not quiet:
        print(f"GCN local-only RMSE={r[0]:.4f} MAE={r[1]:.4f} R2={r[2]:.3f} params={r[3]:,}")

    if not quiet:
        print("\nTraining full ST-GNN...")
    torch.manual_seed(seed)
    stgnn = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=args.hidden_dim_stgnn, n_heads=args.n_heads_stgnn, t_steps=t_steps, n_local_feat=n_local_feat, n_climate_feat=len(meta["climate_feat_names"]))
    r = train_torch_baseline(stgnn, train_loader, val_loader, test_loader, device, n_local_feat, t_steps, False)
    rows.append(("ST-GNN (full)", *r))
    if not quiet:
        print(f"ST-GNN full RMSE={r[0]:.4f} MAE={r[1]:.4f} R2={r[2]:.3f} params={r[3]:,}")

    if not quiet:
        print(f"\n{'='*72}")
        print(f"BASELINE COMPARISON, seed={seed}")
        print(f"{'='*72}")
        print(f"{'Model':<26}{'RMSE':>9}{'MAE':>9}{'R2':>8}{'Params':>12}")
        print("-" * 72)
        for name, rmse, mae, r2, p in rows:
            pstr = f"{p:,}" if p else "--"
            print(f"{name:<26}{rmse:>9.4f}{mae:>9.4f}{r2:>8.3f}{pstr:>12}")
        print("-" * 72)
        best = min(rows, key=lambda x: x[1])
        print(f"\nLowest RMSE: {best[0]} ({best[1]:.4f})")
        print("\nNOTE: this is a SINGLE seed. Before drawing any conclusion from a gap under ~5%, run: python src/baselines.py --seeds 0 1 2 3 4")
    return rows

if __name__ == "__main__":
    main()
