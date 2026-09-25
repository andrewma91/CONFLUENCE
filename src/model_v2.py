import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(pos*div)
        pe[:, 1::2] = torch.cos(pos*div[:d_model // 2])
        self.register_buffer("pe",pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[2]
        return x+self.pe[:T].T.unsqueeze(0)

class TemporalEncoderV2(nn.Module):
    def __init__(self, n_features: int, t_steps: int, hidden_dim: int):
        super().__init__()
        self.n_features = n_features
        self.t_steps=t_steps
        self.proj = nn.Conv1d(n_features, hidden_dim, 1)
        self.pe = SinusoidalPositionalEncoding(hidden_dim, max_len=t_steps + 4)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1)
        self.norm2 = nn.LayerNorm(hidden_dim)
        # GLU: project to 2*hidden, split and gate
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim*2,3,padding=1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        h = x.view(N, self.n_features, self.t_steps)

        h = self.proj(h)
        h = self.pe(h)

        r = h
        h = self.norm1(h.permute(0,2,1)).permute(0,2,1)
        h = F.relu(self.conv1(h))+r

        r=h
        h = self.norm2(h.permute(0,2,1)).permute(0,2,1)
        h2 = self.conv2(h)
        h_gate, h_val = h2.chunk(2, dim=1)
        h = torch.sigmoid(h_gate) * h_val + r

        return self.dropout(h[:, :, -1])

class GNNEncoderV2(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int = 4, edge_dim: int = 1):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // n_heads,heads=n_heads, concat=True,edge_dim=edge_dim, dropout=0.3)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim // n_heads, heads=n_heads, concat=True, edge_dim=edge_dim, dropout=0.3)
        self.conv3 = GATv2Conv(hidden_dim, hidden_dim // n_heads,heads=n_heads, concat=True,edge_dim=edge_dim, dropout=0.3)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor = None) -> torch.Tensor:
        # vars here

        return h

class CrossScaleAttentionV2(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=0.3, batch_first=True)
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(nn.Linear(hidden_dim, hidden_dim*2), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden_dim * 2, hidden_dim), nn.Dropout(0.3))

    def forward(self, local_h, climate_h, n_local, n_climate, B):
        q = local_h.view(B, n_local, -1)
        k = climate_h.view(B, n_climate, -1)

        q_norm = self.norm_q(q)
        k_norm = self.norm_kv(k)
        attended, _ = self.attn(q_norm, k_norm, k_norm)
        q = q + attended

        q = q + self.ff(self.norm_ff(q))

        return q.reshape(B * n_local, -1)

class ProbabilisticHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU())
        self.mean_head = nn.Linear(hidden_dim // 2, 1)
        self.logvar_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x):
        h = self.shared(x)
        mean = self.mean_head(h).squeeze(-1)
        log_var = self.logvar_head(h).squeeze(-1).clamp(-6, 4)
        return mean, log_var

class STGNNv2(nn.Module):
    def __init__(self, f_local: int, f_climate: int, hidden_dim: int = 128, n_heads: int = 4, t_steps: int = 8, n_local_feat: int = 5, n_climate_feat: int = 6, probabilistic: bool = True):
        super().__init__()
        self.probabilistic = probabilistic

        self.local_temporal = TemporalEncoderV2(n_local_feat, t_steps, hidden_dim)
        self.climate_temporal = TemporalEncoderV2(n_climate_feat, t_steps, hidden_dim)
        self.local_gnn = GNNEncoderV2(hidden_dim, n_heads)
        self.climate_gnn = GNNEncoderV2(hidden_dim, n_heads)
        self.cross_attn = CrossScaleAttentionV2(hidden_dim, n_heads)
        self.head = ProbabilisticHead(hidden_dim)
