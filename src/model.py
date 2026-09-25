import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class TemporalEncoder(nn.Module):
    def __init__(self, n_features: int, t_steps: int, hidden_dim: int):
        super().__init__()
        self.n_features = n_features
        self.t_steps = t_steps
        self.conv1=nn.Conv1d(n_features, hidden_dim, kernel_size=3, padding=1)
        self.conv2=nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm1=nn.LayerNorm(t_steps)
        self.norm2=nn.LayerNorm(t_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        x3 = x.view(N, self.n_features, self.t_steps)
        h = F.relu(self.conv1(x3))
        h = self.norm1(h)
        h = F.relu(self.conv2(h))
        h = self.norm2(h)

        return h[:, :, -1]


class GNNEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.conv1=GCNConv(hidden_dim, hidden_dim)
        self.conv2=GCNConv(hidden_dim, hidden_dim)
        self.norm1=nn.LayerNorm(hidden_dim)
        self.norm2=nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h2 = self.norm2(self.conv2(h, edge_index))
        return F.relu(h + h2)   # residual

class CrossScaleAttention(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int):
        super().__init__()
        assert hidden_dim % n_heads == 0, (f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})")
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        local_h: torch.Tensor, climate_h: torch.Tensor, n_local: int, n_climate: int, B: int) -> torch.Tensor:
        q = local_h.view(B, n_local, -1)
        k = climate_h.view(B, n_climate, -1)
        attended, _ = self.attn(q, k, k)
        return self.norm(q + attended).reshape(B * n_local, -1)

class STGNN(nn.Module):
    def __init__(self, f_local: int, f_climate: int, hidden_dim: int = 64, out_dim: int = 1, n_heads: int = 4, t_steps: int = 8, n_local_feat: int = 5, n_climate_feat: int = 6):
        super().__init__()
        self.local_temporal = TemporalEncoder(n_local_feat, t_steps, hidden_dim)
        self.climate_temporal = TemporalEncoder(n_climate_feat, t_steps, hidden_dim)
        self.local_gnn = GNNEncoder(hidden_dim)
        self.climate_gnn = GNNEncoder(hidden_dim)
        self.cross_attn = CrossScaleAttention(hidden_dim, n_heads)
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden_dim, out_dim))

    def forward(self, batch) -> torch.Tensor:
        B = batch.num_graphs
        n_local = batch.x.shape[0] // B
        n_clim = batch.x_climate.shape[0] // B

        h_local = self.local_temporal(batch.x)
        h_climate = self.climate_temporal(batch.x_climate)

        h_local = self.local_gnn(h_local, batch.edge_index)

        edge_clim_global = self._build_climate_edge_index(batch.edge_clim, B, n_clim, batch.x.device)
        h_climate = self.climate_gnn(h_climate, edge_clim_global)

        h_local = self.cross_attn(h_local, h_climate, n_local, n_clim, B)

        return self.mlp(h_local).squeeze(-1)  # [B*n_local]

    @staticmethod
    def _build_climate_edge_index(edge_clim: torch.Tensor, B: int, n_clim: int,device: torch.device) -> torch.Tensor:
        E = edge_clim.shape[1]
        ec = edge_clim.view(B, 2, E)
        offsets = torch.arange(B, device=device).view(B, 1, 1)*n_clim
        return (ec + offsets).permute(1, 0, 2).reshape(2, -1)

if __name__ == "__main__":
    import sys, json
    sys.path.insert(0, "src")
    from dataset import make_splits

    with open("data/processed/meta.json") as f:
        meta = json.load(f)

    model = STGNN(f_local = meta["f_local"], f_climate = meta["f_climate"], t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]))
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,}")
    for name, m in model.named_children():
        print(f" {name}: {sum(p.numel() for p in m.parameters()):,}")

    print()
    model.eval()
    for bs in [1, 4, 16, 32]:
        loader, *_ = make_splits("data/processed", batch_size=bs)
        for batch in loader:
            with torch.no_grad():
                out = model(batch)
            assert out.shape == (batch.x.shape[0],), f"Wrong shape: {out.shape}"
            assert not torch.isnan(out).any(), "NaN in output"
            assert not torch.isinf(out).any(), "Inf in output"
        print(f" bs={bs}: all batches OK")
    print("All forward passes clean.")
