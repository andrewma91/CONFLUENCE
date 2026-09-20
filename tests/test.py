import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import numpy as np
from torch_geometric.data import Data, Batch

from model import STGNN, TemporalEncoder, GNNEncoder, CrossScaleAttention

N_LOCAL = 12
N_CLIMATE = 6
T_STEPS = 8
F_LOCAL = 5 * T_STEPS
F_CLIMATE = 6 * T_STEPS
HIDDEN = 64


def make_dummy_batch(batch_size: int = 4) -> Batch:
    local_edges = torch.tensor([[0,1,2,3,4,5,6,7,8,9,10, 0,3,6],[1,2,3,4,5,6,7,8,9,10,11,2,5,8]],dtype=torch.long)
    clim_edges = torch.tensor([[0,1,2,3, 1,2,3,4, 2,3,4,5, 0,1,2,3,4,5],[1,2,3,4, 0,1,2,3, 3,4,5,6, 2,3,4,5,6,7][:18]],dtype=torch.long)
    clim_edges = torch.tensor([[0,1,2,3,4,5, 1,2,3,4,5,0],[1,2,3,4,5,0, 0,1,2,3,4,5]], dtype=torch.long)

    samples = []
    for _ in range(batch_size):
        samples.append(Data(x = torch.randn(N_LOCAL, F_LOCAL), edge_index = local_edges.clone(), y = torch.rand(N_LOCAL), x_climate = torch.randn(N_CLIMATE, F_CLIMATE), edge_clim = clim_edges.clone()))
    return Batch.from_data_list(samples)

def test_temporal_encoder_shape():
    enc = TemporalEncoder(n_features=5, t_steps=T_STEPS, hidden_dim=HIDDEN)
    x = torch.randn(N_LOCAL, F_LOCAL)
    out = enc(x)
    assert out.shape == (N_LOCAL, HIDDEN), f"Got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in TemporalEncoder output"

def test_gnn_encoder_shape():
    enc = GNNEncoder(hidden_dim=HIDDEN)
    x = torch.randn(N_LOCAL, HIDDEN)
    edge_index = torch.tensor([[0,1,2],[1,2,0]], dtype=torch.long)
    out = enc(x, edge_index)
    assert out.shape == (N_LOCAL, HIDDEN), f"Got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in GNNEncoder output"

def test_cross_scale_attention_shape():
    attn = CrossScaleAttention(hidden_dim=HIDDEN, n_heads=4)
    B = 4
    local_h = torch.randn(B * N_LOCAL, HIDDEN)
    climate_h = torch.randn(B * N_CLIMATE, HIDDEN)
    out = attn(local_h, climate_h, N_LOCAL, N_CLIMATE, B)
    assert out.shape == (B * N_LOCAL, HIDDEN), f"Got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in CrossScaleAttention output"

def test_model_forward_single():
    model = STGNN(f_local=F_LOCAL, f_climate=F_CLIMATE, hidden_dim=HIDDEN, t_steps=T_STEPS)
    model.eval()
    batch = make_dummy_batch(batch_size=1)
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (N_LOCAL,), f"Got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in model output (bs=1)"


def test_model_forward_batched():
    model = STGNN(f_local=F_LOCAL, f_climate=F_CLIMATE, hidden_dim=HIDDEN, t_steps=T_STEPS)
    model.eval()
    batch = make_dummy_batch(batch_size=8)
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (8 * N_LOCAL,), f"Got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in model output (bs=8)"

def test_model_backward():
    model = STGNN(f_local=F_LOCAL, f_climate=F_CLIMATE, hidden_dim=HIDDEN, t_steps=T_STEPS)
    batch = make_dummy_batch(batch_size=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    model.train()
    optimizer.zero_grad()
    pred = model(batch)
    loss = criterion(pred, batch.y)
    loss.backward()
    optimizer.step()

    assert loss.item() > 0, "Loss should be positive"
    assert not torch.isnan(loss), "NaN loss"


def test_climate_edge_index_fix():
    B = 4
    n_clim = N_CLIMATE
    E = 12
    edge_per_graph = torch.randint(0, n_clim, (2, E))
    stacked = edge_per_graph.repeat(B, 1)

    global_edges = STGNN._build_climate_edge_index(stacked, B, n_clim, torch.device("cpu"))
    assert global_edges.shape == (2, B * E), f"Got {global_edges.shape}"
    for i in range(B):
        seg = global_edges[:, i*E : (i+1)*E]
        assert seg.min() >= i * n_clim, f"Graph {i}: min node id too low"
        assert seg.max() <  (i+1) * n_clim, f"Graph {i}: max node id too high"

def test_parameter_count():
    model = STGNN(f_local=F_LOCAL, f_climate=F_CLIMATE, hidden_dim=HIDDEN, t_steps=T_STEPS)
    total = sum(p.numel() for p in model.parameters())
    assert 50_000 < total < 200_000, f"Unexpected param count: {total:,}"


ALL_TESTS = [test_temporal_encoder_shape, test_gnn_encoder_shape, test_cross_scale_attention_shape, test_model_forward_single, test_model_forward_batched, test_model_backward, test_climate_edge_index_fix, test_parameter_count]


if __name__ == "__main__":
    print(f"Running {len(ALL_TESTS)} tests...\n")
    passed, failed = 0, []
    for test in ALL_TESTS:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__}: {e}")
            failed.append(test.__name__)

    print(f"\n{'='*40}")
    print(f"{passed}/{len(ALL_TESTS)} tests passed.")
    if failed:
        print("Failed:", failed)
        sys.exit(1)
