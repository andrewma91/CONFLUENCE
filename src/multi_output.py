import os
import sys
sys.path.insert(0, "src")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import r2_score
from torch_geometric.nn import GCNConv

from dataset import make_splits

class TemporalEncoder(nn.Module):
    def __init__(self, n_features, t_steps, hidden_dim):
        super().__init__()
        self.n_features = n_features
        self.t_steps = t_steps
        self.conv1 = nn.Conv1d(n_features, hidden_dim, 3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1)
        self.norm1 = nn.LayerNorm(t_steps)
        self.norm2 = nn.LayerNorm(t_steps)

    def forward(self, x):
        N = x.shape[0]
        h = x.view(N, self.n_features, self.t_steps)
        h = F.relu(self.norm1(self.conv1(h)))
        h = F.relu(self.norm2(self.conv2(h)))
        return h[:, :, -1]


class GNNEncoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index):
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h2 = self.norm2(self.conv2(h, edge_index))
        return F.relu(h + h2)


class CrossScaleAttention(nn.Module):
    def __init__(self, hidden_dim, n_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, local_h, climate_h, n_local, n_climate, B):
        q = local_h.view(B, n_local, -1)
        k = climate_h.view(B, n_climate, -1)
        attended, _ = self.attn(q, k, k)
        return self.norm(q + attended).reshape(B*n_local, -1)


class MultiOutputSTGNN(nn.Module):
    def __init__(self, f_local, f_climate, hidden_dim=64, n_heads=4, t_steps=8, n_local_feat=5, n_climate_feat=6, n_outputs=3):
        super().__init__()
        self.n_outputs = n_outputs

        self.local_temporal = TemporalEncoder(n_local_feat, t_steps, hidden_dim)
        self.climate_temporal = TemporalEncoder(n_climate_feat, t_steps, hidden_dim)
        self.local_gnn = GNNEncoder(hidden_dim)
        self.climate_gnn = GNNEncoder(hidden_dim)
        self.cross_attn = CrossScaleAttention(hidden_dim, n_heads)

        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden_dim // 2, 1))
            for _ in range(n_outputs)])

    def forward(self, batch):
        B = batch.num_graphs
        n_local = batch.x.shape[0] // B
        n_clim = batch.x_climate.shape[0] // B

        h_local = self.local_temporal(batch.x)
        h_climate = self.climate_temporal(batch.x_climate)
        h_local = self.local_gnn(h_local, batch.edge_index)

        E = batch.edge_clim.shape[1]
        ec = batch.edge_clim.view(B, 2, E)
        offsets = torch.arange(B, device=batch.x.device).view(B,1,1)*n_clim
        edge_clim_global = (ec + offsets).permute(1,0,2).reshape(2,-1)
        h_climate = self.climate_gnn(h_climate, edge_clim_global)

        h_local = self.cross_attn(h_local, h_climate, n_local, n_clim, B)

        return torch.cat([head(h_local) for head in self.heads], dim=1)


class WeightedMSELoss(nn.Module):
    def __init__(self, task_weights=None, n_outputs=3):
        super().__init__()
        if task_weights is None:
            task_weights = [1.0] * n_outputs
        w = torch.tensor(task_weights, dtype=torch.float)
        self.register_buffer("weights", w / w.sum())

    def forward(self, pred, target):
        losses = [(pred[:, i] - target[:, i]).pow(2).mean()
                  for i in range(pred.shape[1])]
        return sum(w*l for w, l in zip(self.weights, losses))

def make_multi_target_batch(batch, meta):
    n_features = len(meta["local_feat_names"])
    t_steps = meta["t_steps"]

    x_reshaped = batch.x.view(-1, n_features, t_steps)
    sf_last = x_reshaped[:, 0, -1]
    sm_last = x_reshaped[:, 1, -1]

    return torch.stack([batch.y, sf_last, sm_last], dim=1)

def train_multi_output(data_dir="data/processed", epochs=50, hidden_dim=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, meta = make_splits(data_dir, batch_size=32)
    print()

    model = MultiOutputSTGNN(f_local = meta["f_local"], f_climate = meta["f_climate"], hidden_dim = hidden_dim, t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]), n_outputs = 3).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}  (3 output heads)")

    criterion = WeightedMSELoss(task_weights=[2.0, 1.0, 1.0])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val = float("inf")
    best_state = None
    patience = 0
    PATIENCE = 10

    OUTPUT_NAMES = ["NDVI", "Streamflow", "SoilMoisture"]

    print(f"\n{'Epoch':>5}  {'Train':>8}  {'Val':>8}  " f"{'NDVI_R2':>7}  {'SF_R2':>6}  {'SM_R2':>6}")
    print("─" * 52)

    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            target = make_multi_target_batch(batch, meta)
            optimizer.zero_grad()
            pred = model(batch)
            loss = criterion(pred, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_total += loss.item()

        model.eval()
        val_total = 0.0
        all_preds = [[] for _ in range(3)]
        all_trues = [[] for _ in range(3)]
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                target = make_multi_target_batch(batch, meta)
                pred = model(batch)
                val_total += criterion(pred, target).item()
                for i in range(3):
                    all_preds[i].append(pred[:, i].cpu().numpy())
                    all_trues[i].append(target[:, i].cpu().numpy())

        val_loss = val_total / len(val_loader)
        r2s = [r2_score(np.concatenate(all_trues[i]), np.concatenate(all_preds[i])) for i in range(3)]
        scheduler.step(val_loss)

        tag = ""
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
            tag = "  *"
        else:
            patience += 1

        print(f"{epoch:>5}  {train_total/len(train_loader):>8.5f}  " f"{val_loss:>8.5f}" f"{r2s[0]:>7.3f}  {r2s[1]:>6.3f}  {r2s[2]:>6.3f}{tag}")

        if patience >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    model.eval()

    all_preds = [[] for _ in range(3)]
    all_trues = [[] for _ in range(3)]
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            target = make_multi_target_batch(batch, meta)
            pred = model(batch)
            for i in range(3):
                all_preds[i].append(pred[:, i].cpu().numpy())
                all_trues[i].append(target[:, i].cpu().numpy())

    print(f"\n{'='*52}")
    print("Test results per output:")
    for i, name in enumerate(OUTPUT_NAMES):
        p = np.concatenate(all_preds[i])
        t = np.concatenate(all_trues[i])
        rmse = float(np.sqrt(((p - t)**2).mean()))
        r2 = float(r2_score(t, p))
        print(f"  {name:<14}  RMSE={rmse:.4f}  R²={r2:.4f}")
    print(f"{'='*52}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": {"hidden_dim": hidden_dim, "n_outputs": 3}, "meta": meta, "output_names":OUTPUT_NAMES}, "checkpoints/multi_output_model.pt")
    print("\nSaved -> checkpoints/multi_output_model.pt")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=64)
    args = parser.parse_args()
    train_multi_output(args.data_dir, args.epochs, args.hidden_dim)
