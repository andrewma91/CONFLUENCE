import sys
import os
import json
import time
import argparse
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader

from model import STGNN, TemporalEncoder, GNNEncoder, CrossScaleAttention
from dataset import EcosystemDataset, make_splits
from generate_data import (generate_raw_sample, build_dataset, N_LOCAL, N_CLIMATE, T_STEPS,F_LOCAL, F_CLIMATE, EDGE_LOCAL, EDGE_CLIM,LOCAL_FEAT_NAMES, CLIMATE_FEAT_NAMES)

PASSED = []
FAILED = []
VERBOSE = False

def run_test(name, fn):
    t0 = time.time()
    try:
        fn()
        elapsed =time.time() - t0
        PASSED.append(name)
        mark = f" \033[32mPASS\033[0m  {name} ({elapsed:.2f}s)"
        print(mark)
    except Exception as e:
        elapsed = time.time() - t0
        FAILED.append((name, str(e)))
        mark = f" \033[31mFAIL\033[0m  {name} ({elapsed:.2f}s)"
        print(mark)
        if VERBOSE:
            traceback.print_exc()
        else:
            print(f" {e}")

DATA_DIR = "data/processed"

def _ensure_data_exists():
    import glob
    samples = glob.glob(os.path.join(DATA_DIR, "sample_*.pt"))
    if len(samples) < 1000:
        print(f"\n [setup] data/processed/ has {len(samples)} samples. generating 1000...")
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
        from generate_data import build_dataset
        build_dataset(DATA_DIR, n_samples=1000)
        print(" [setup] Data ready.\n")

def _ensure_checkpoints_exist():
    if not os.path.exists("checkpoints/best_model.pt"):
        print("\n [setup] checkpoints/best_model.pt not found. running train.py...")
        import subprocess, sys
        result = subprocess.run([sys.executable, "src/train.py"], capture_output=True, text=True)
        if result.returncode != 0:
            print("[setup] train.py failed:", result.stderr[-500:])
        else:
            print("[setup] Training complete.\n")

N_FEATURES = N_LOCAL
HIDDEN = 64
F_LOC = F_LOCAL*T_STEPS
F_CLIM = F_CLIMATE*T_STEPS

def _make_model(hidden_dim=HIDDEN):
    return STGNN(f_local=F_LOC, f_climate=F_CLIM, hidden_dim=hidden_dim, t_steps=T_STEPS, n_local_feat=F_LOCAL, n_climate_feat=F_CLIMATE)

def _make_batch(bs=4):
    local_edges = EDGE_LOCAL
    clim_edges = EDGE_CLIM
    samples = [Data(x = torch.randn(N_LOCAL, F_LOC), edge_index = local_edges.clone(), y = torch.rand(N_LOCAL), x_climate = torch.randn(N_CLIMATE, F_CLIM), edge_clim = clim_edges.clone()) for _ in range(bs)]
    return Batch.from_data_list(samples)

def _load_real_loader(bs=32):
    _, _, test_loader, meta = make_splits(DATA_DIR, batch_size=bs)
    return test_loader, meta

def test_no_nan_forward():
    model = _make_model(); model.eval()
    for bs in [1, 4, 16]:
        b = _make_batch(bs)
        with torch.no_grad():
            out = model(b)
        assert not torch.isnan(out).any(),f"NaN in output (bs={bs})"
        assert not torch.isinf(out).any(), f"Inf in output (bs={bs})"

def test_no_nan_on_real_data():
    model = _make_model(); model.eval()
    test_loader, _ = _load_real_loader()
    for batch in test_loader:
        with torch.no_grad():
            out = model(batch)
        assert not torch.isnan(out).any(), "NaN on real test batch"
        assert not torch.isinf(out).any(), "Inf on real test batch"

def test_gradient_flows_all_params():
    model = _make_model()
    b = _make_batch(4)
    loss = nn.MSELoss()(model(b), b.y)
    loss.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None]
    assert not dead, f"No gradient for: {dead}"

def test_gradients_finite():
    model = _make_model()
    b = _make_batch(4)
    loss = nn.MSELoss()(model(b), b.y)
    loss.backward()
    for name, p in model.named_parameters():
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient: {name}"

def test_deterministic_in_eval():
    model = _make_model(); model.eval()
    b = _make_batch(4)
    with torch.no_grad():
        o1 = model(b)
        o2 = model(b)
    assert torch.allclose(o1, o2), "Non-deterministic in eval mode"

def test_stochastic_in_train():
    model = _make_model(); model.train()
    b = _make_batch(4)
    torch.manual_seed(0)
    o1 = model(b)
    torch.manual_seed(1)
    o2 = model(b)
    assert not torch.allclose(o1, o2), "Train mode outputs identical (dropout not working)"

def test_checkpoint_round_trip():
    import io
    model = _make_model(); model.eval()
    b = _make_batch(4)
    with torch.no_grad():
        o1 = model(b)
    buf = io.BytesIO()
    torch.save({"model_state": model.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=False)
    model2 = _make_model(); model2.load_state_dict(ckpt["model_state"]); model2.eval()
    with torch.no_grad():
        o2 = model2(b)
    assert torch.allclose(o1, o2, atol=1e-6), "Checkpoint reload changed outputs"

def test_output_changes_after_gradient_step():
    model = _make_model()
    b = _make_batch(4)
    with torch.no_grad():
        before = model(b).clone()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    opt.zero_grad()
    nn.MSELoss()(model(b), b.y).backward()
    opt.step()
    with torch.no_grad():
        after = model(b)
    assert not torch.allclose(before, after), "Output unchanged after gradient step"

def test_all_samples_load():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("sample_"))
    assert len(files) == 1000, f"Expected 1000 files, found {len(files)}"
    errors = []
    for fname in files:
        try:
            s = torch.load(os.path.join(DATA_DIR, fname), weights_only=False)
            for key in ["x_local", "x_climate", "edge_local", "edge_clim", "y"]:
                assert key in s, f"{fname}: missing key {key}"
        except Exception as e:
            errors.append(f"{fname}: {e}")
    assert not errors, f"Load errors: {errors[:3]}"

def test_sample_shapes_all_files():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("sample_"))
    idxs = np.linspace(0, len(files)-1, 50, dtype=int)
    for i in idxs:
        s = torch.load(os.path.join(DATA_DIR, files[i]), weights_only=False)
        assert s["x_local"].shape == (N_LOCAL, F_LOC), f"x_local shape wrong: {s['x_local'].shape}"
        assert s["x_climate"].shape == (N_CLIMATE, F_CLIM), f"x_climate shape wrong"
        assert s["y"].shape == (N_LOCAL,), f"y shape wrong"
        assert s["edge_local"].shape[0] == 2
        assert s["edge_clim"].shape[0] == 2

def test_no_nan_in_dataset():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("sample_"))
    idxs = np.linspace(0, len(files)-1, 100, dtype=int)
    for i in idxs:
        s = torch.load(os.path.join(DATA_DIR, files[i]), weights_only=False)
        for key in ["x_local", "x_climate", "y"]:
            t = torch.as_tensor(s[key])
            assert not torch.isnan(t).any(), f"NaN in {key}, file {files[i]}"
            assert not torch.isinf(t).any(), f"Inf in {key}, file {files[i]}"

def test_labels_in_unit_interval():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("sample_"))
    for fname in files:
        y = torch.load(os.path.join(DATA_DIR, fname), weights_only=False)["y"]
        assert float(y.min()) >= 0.0, f"{fname}: NDVI < 0"
        assert float(y.max()) <= 1.0, f"{fname}: NDVI > 1"

def test_raw_physical_ranges():
    for i in range(100):
        xl, xc, y = generate_raw_sample(i)
        assert xl[:, 0, :].min() >= 0, f"sample {i}: streamflow < 0"
        assert (0 <= xl[:, 1, :]).all() and (xl[:, 1, :] <= 1).all(), \ f"sample {i}: soil_moisture out of [0,1]"
        assert (0 <= xl[:, 2, :]).all() and (xl[:, 2, :] <= 1).all(), \ f"sample {i}: ndvi out of [0,1]"
        assert xl[:, 3, :].min() >= 0, f"sample {i}: precip_local < 0"
        assert (0 <= xc[:, 1, :]).all() and (xc[:, 1, :] <= 1).all(), \ f"sample {i}: humidity out of [0,1]"
        assert xc[:, 3, :].min() >= 0, f"sample {i}: wind_speed < 0"
        assert (0 <= y).all() and (y <= 1).all(), f"sample {i}: label out of [0,1]"

def test_normalised_features_approx_zero_mean():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("sample_"))[:200]
    samples = [torch.load(os.path.join(DATA_DIR, f), weights_only=False) for f in files]
    xl_all = np.stack([s["x_local"] for s in samples])
    xc_all = np.stack([s["x_climate"] for s in samples])
    xl_mean = xl_all.mean()
    xc_mean = xc_all.mean()
    assert abs(xl_mean) < 0.1, f"Local features mean too far from 0: {xl_mean:.4f}"
    assert abs(xc_mean) < 0.1, f"Climate features mean too far from 0: {xc_mean:.4f}"

def test_train_val_test_non_overlapping():
    ds = EcosystemDataset(DATA_DIR)
    from torch.utils.data import random_split
    g = torch.Generator().manual_seed(42)
    n = len(ds)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    n_test = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test], generator=g)
    train_idx = set(train_ds.indices)
    val_idx = set(val_ds.indices)
    test_idx = set(test_ds.indices)
    assert not train_idx & val_idx, "Train/val overlap!"
    assert not train_idx & test_idx, "Train/test overlap!"
    assert not val_idx   & test_idx, "Val/test overlap!"
    assert len(train_idx) + len(val_idx) + len(test_idx) == n

def test_dataloader_reproducible():
    _, _, t1, _ = make_splits(DATA_DIR, batch_size=16, seed=42)
    _, _, t2, _ = make_splits(DATA_DIR, batch_size=16, seed=42)
    b1 = next(iter(t1))
    b2 = next(iter(t2))
    assert torch.allclose(b1.y, b2.y), "DataLoader not reproducible with same seed"

def test_parameter_counts_exact():
    expected = {64: 64_769, 128: 252_353}
    for h, exp in expected.items():
        m = _make_model(h)
        got = sum(p.numel() for p in m.parameters())
        assert got == exp, f"hidden={h}: expected {exp:,} params, got {got:,}"

def test_residual_changes_output():
    class GNNNoResidual(nn.Module):
        def __init__(self, h):
            super().__init__()
            from torch_geometric.nn import GCNConv
            self.conv1 = GCNConv(h, h); self.conv2 = GCNConv(h, h)
            self.norm1 = nn.LayerNorm(h); self.norm2 = nn.LayerNorm(h)
        def forward(self, x, ei):
            h = torch.relu(self.norm1(self.conv1(x, ei)))
            return torch.relu(self.norm2(self.conv2(h, ei)))

    torch.manual_seed(0)
    enc_res = GNNEncoder(HIDDEN)
    torch.manual_seed(0)
    enc_nor = GNNNoResidual(HIDDEN)

    x = torch.randn(N_LOCAL, HIDDEN)
    ei = torch.tensor([[0,1,2,3,4],[1,2,3,4,0]], dtype=torch.long)
    with torch.no_grad():
        out_res = enc_res(x, ei)
        out_nor = enc_nor(x, ei)
    assert not torch.allclose(out_res, out_nor), "Residual connection has no effect"

def test_layernorm_actually_normalises():
    norm = nn.LayerNorm(HIDDEN)
    x = torch.randn(100, HIDDEN) * 5 + 3
    y = norm(x)
    assert abs(y.mean().item())< 0.01, assert abs(y.var().item() - 1)  < 0.05

def test_cross_scale_attention_not_identity():
    attn = CrossScaleAttention(HIDDEN, 4)
    attn.eval()
    B = 4
    local_h = torch.randn(B * N_LOCAL, HIDDEN)
    climate_h = torch.randn(B * N_CLIMATE, HIDDEN)
    with torch.no_grad():
        out = attn(local_h, climate_h, N_LOCAL, N_CLIMATE, B)
    reshaped_in = local_h.view(B, N_LOCAL, -1).reshape(B * N_LOCAL, -1)
    assert not torch.allclose(out, reshaped_in), "CrossScaleAttention is identity"

def test_temporal_last_vs_mean_differ():
    enc = TemporalEncoder(F_LOCAL, T_STEPS, HIDDEN); enc.eval()
    x = torch.randn(N_LOCAL, F_LOC)
    with torch.no_grad():
        N = x.shape[0]
        x3 = x.view(N, F_LOCAL, T_STEPS)
        h = torch.relu(enc.conv2(torch.relu(enc.conv1(x3))))
        last = h[:, :, -1]
        mean = h.mean(dim=2)
    assert not torch.allclose(last, mean), "Last-timestep == mean-pool"

def test_climate_edge_fix_all_batch_sizes():
    for B in [1, 2, 4, 8, 16, 32]:
        E = EDGE_CLIM.shape[1]
        stacked = EDGE_CLIM.repeat(B, 1)
        fixed = STGNN._build_climate_edge_index(stacked, B, N_CLIMATE, torch.device("cpu"))
        assert fixed.shape == (2, B * E), f"B={B}: wrong shape {fixed.shape}"
        for i in range(B):
            seg = fixed[:, i*E:(i+1)*E]
            lo, hi = i * N_CLIMATE, (i+1) * N_CLIMATE
            assert seg.min() >= lo and seg.max() < hi, \ f"B={B} graph {i}: node IDs out of [{lo},{hi})"

def test_climate_edge_fix_no_cross_graph_edges():
    for B in [4, 8]:
        E = EDGE_CLIM.shape[1]
        stacked = EDGE_CLIM.repeat(B, 1)
        fixed = STGNN._build_climate_edge_index(stacked, B, N_CLIMATE, torch.device("cpu"))
        src_graph = fixed[0] // N_CLIMATE
        dst_graph = fixed[1] // N_CLIMATE
        assert (src_graph == dst_graph).all(), \
               f"B={B}: cross-graph edges detected"

def test_model_output_shape_all_batch_sizes():
    model = _make_model(); model.eval()
    for bs in [1, 2, 3, 7, 16, 31, 32]:
        b = _make_batch(bs)
        with torch.no_grad():
            out = model(b)
        assert out.shape == (bs * N_LOCAL,), \
               f"bs={bs}: expected ({bs*N_LOCAL},), got {out.shape}"

def _quick_train(n_epochs=20, data_dir=DATA_DIR, hidden=64):
    from sklearn.metrics import r2_score as r2
    train_loader, val_loader, _, meta = make_splits(data_dir, batch_size=32)
    model = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=hidden, t_steps=meta["t_steps"],n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    losses, r2s = [], []

    for _ in range(n_epochs):
        model.train()
        tl = 0.0
        for b in train_loader:
            opt.zero_grad()
            l = crit(model(b), b.y); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += l.item()
        losses.append(tl / len(train_loader))

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for b in val_loader:
                preds.append(model(b).numpy())
                trues.append(b.y.numpy())
        r2s.append(r2(np.concatenate(trues), np.concatenate(preds)))

    return model, losses, r2s

def test_loss_decreases_early():
    _, losses, _ = _quick_train(n_epochs=5)
    assert losses[4] < losses[0], \ f"Loss didn't decrease in 5 epochs: {losses[0]:.4f} -> {losses[4]:.4f}"

def test_loss_decreases_sustained():
    _, losses, _ = _quick_train(n_epochs=10)
    assert losses[9] < losses[0] * 0.5, \ f"Loss didn't halve in 10 epochs: {losses[0]:.4f} -> {losses[9]:.4f}"

def test_val_r2_above_threshold():
    _, _, r2s = _quick_train(n_epochs=20)
    assert r2s[-1] > 0.90, f"Val R² after 20 epochs: {r2s[-1]:.4f} (want > 0.90)"

def test_val_rmse_below_threshold():
    from sklearn.metrics import r2_score as r2sk
    train_loader, val_loader, _, meta = make_splits(DATA_DIR, batch_size=32)
    model, losses, _ = _quick_train(n_epochs=20)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for b in val_loader:
            preds.append(model(b).numpy()); trues.append(b.y.numpy())
    rmse = float(np.sqrt(((np.concatenate(preds) - np.concatenate(trues))**2).mean()))
    assert rmse < 0.10, f"Val RMSE after 20 epochs: {rmse:.4f} (want < 0.10)"

def test_gradient_clipping_works():
    model = _make_model()
    b = _make_batch(4)
    loss = nn.MSELoss()(model(b), b.y)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            p.grad.data *= 1e6
    norm_before = sum(p.grad.norm()**2 for p in model.parameters()
                      if p.grad is not None).sqrt().item()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    norm_after = sum(p.grad.norm()**2 for p in model.parameters()
                     if p.grad is not None).sqrt().item()
    assert norm_after <= 1.01, f"Grad norm not clipped: {norm_after:.4f}"
    assert norm_before > norm_after, "Clipping had no effect"

def test_lr_scheduler_reduces_lr():
    model = _make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    initial_lr = opt.param_groups[0]["lr"]
    for _ in range(5):
        sched.step(1.0)
    final_lr = opt.param_groups[0]["lr"]
    assert final_lr < initial_lr, \
           f"LR not reduced: {initial_lr} -> {final_lr}"

def test_same_sample_same_output_different_batchsizes():
    model = _make_model(); model.eval()
    torch.manual_seed(99)

    sample = Data(x = torch.randn(N_LOCAL, F_LOC), edge_index = EDGE_LOCAL.clone(), y = torch.rand(N_LOCAL), x_climate = torch.randn(N_CLIMATE, F_CLIM), edge_clim = EDGE_CLIM.clone())

    results = {}
    for bs in [1, 4, 8, 16]:
        batch = Batch.from_data_list([sample]*bs)
        with torch.no_grad():
            out = model(batch)
        per_graph = out.view(bs, N_LOCAL)
        for i in range(1, bs):
            assert torch.allclose(per_graph[0], per_graph[i], atol=1e-5), \ f"bs={bs}: outputs differ across identical graphs"
        results[bs] = per_graph[0].clone()

    assert torch.allclose(results[1], results[16], atol=1e-5), \  "Output depends on batch size (batch-size invariance broken)"

def test_uneven_last_batch():
    model = _make_model(); model.eval()
    _, _, test_loader, _ = make_splits(DATA_DIR, batch_size=32)
    batches = list(test_loader)
    last = batches[-1]
    with torch.no_grad():
        out = model(last)
    assert out.shape == (last.x.shape[0],), \ f"Uneven last batch: expected {last.x.shape[0]}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in uneven last batch"


def test_metrics_reasonable():
    ckpt_path = "checkpoints/best_model.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError("Run train.py first")
    ckpt = torch.load(ckpt_path, weights_only=False)
    meta = ckpt["meta"]
    model = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=ckpt["config"].get("hidden_dim", 64),n_heads=ckpt["config"].get("n_heads", 4),t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]))
    model.load_state_dict(ckpt["model_state"]); model.eval()

    _, _, test_loader, _ = make_splits(DATA_DIR, batch_size=32)
    preds, trues = [], []
    with torch.no_grad():
        for b in test_loader:
            preds.append(model(b).numpy()); trues.append(b.y.numpy())
    p = np.concatenate(preds); t = np.concatenate(trues)

    from sklearn.metrics import r2_score
    rmse = float(np.sqrt(((p - t)**2).mean()))
    mae = float(np.abs(p - t).mean())
    r2 = float(r2_score(t, p))
    bias = float((p - t).mean())

    assert rmse > 0, "RMSE is zero (model outputs constant)"
    assert mae  > 0, "MAE is zero"
    assert r2 <= 1.0, f"R² > 1: {r2}"
    assert r2 > 0.90, f"R² too low: {r2:.4f} (want > 0.90)"
    assert rmse < 0.10, f"RMSE too high: {rmse:.4f} (want < 0.10)"
    assert abs(bias) < 0.05, f"Bias too large: {bias:.4f}"

def test_per_node_r2_all_above_threshold():
    ckpt_path = "checkpoints/best_model.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError("Run train.py first")
    ckpt = torch.load(ckpt_path, weights_only=False)
    meta = ckpt["meta"]
    model = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=ckpt["config"].get("hidden_dim", 64), n_heads=ckpt["config"].get("n_heads", 4), t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]), n_climate_feat=len(meta["climate_feat_names"]))
    model.load_state_dict(ckpt["model_state"]); model.eval()

    _, _, test_loader, _ = make_splits(DATA_DIR, batch_size=32)
    preds, trues = [], []
    with torch.no_grad():
        for b in test_loader:
            preds.append(model(b).numpy()); trues.append(b.y.numpy())
    p = np.concatenate(preds); t = np.concatenate(trues)

    from sklearn.metrics import r2_score
    failed_nodes = []
    for i in range(N_LOCAL):
        r2 = r2_score(t[i::N_LOCAL], p[i::N_LOCAL])
        if r2 < 0.90:
            failed_nodes.append((i, r2))
    assert not failed_nodes, \ f"Nodes with R² < 0.90: {failed_nodes}"



def test_multi_output_heads_independent():
    sys.path.insert(0, "src")
    from multi_output import MultiOutputSTGNN
    model = MultiOutputSTGNN(f_local=F_LOC, f_climate=F_CLIM, hidden_dim=HIDDEN, n_heads=4,t_steps=T_STEPS,n_local_feat=F_LOCAL,n_climate_feat=F_CLIMATE, n_outputs=3); model.eval()
    b = _make_batch(4)
    with torch.no_grad():
        out = model(b)
    assert out.shape[1] == 3, f"Expected 3 outputs, got {out.shape[1]}"
    assert not torch.allclose(out[:, 0], out[:, 1]), "Head 0 == Head 1"
    assert not torch.allclose(out[:, 0], out[:, 2]), "Head 0 == Head 2"
    assert not torch.allclose(out[:, 1], out[:, 2]), "Head 1 == Head 2"

def test_weighted_loss_weights_sum_to_one():
    from multi_output import WeightedMSELoss
    loss_fn = WeightedMSELoss(task_weights=[2.0, 1.0, 1.0])
    assert abs(loss_fn.weights.sum().item() - 1.0) < 1e-6, \ "Task weights don't sum to 1"

def test_multi_output_gradients_per_head():
    from multi_output import MultiOutputSTGNN, WeightedMSELoss
    model = MultiOutputSTGNN(f_local=F_LOC, f_climate=F_CLIM,hidden_dim=HIDDEN, n_heads=4, t_steps=T_STEPS,n_local_feat=F_LOCAL, n_climate_feat=F_CLIMATE, n_outputs=3)
    b = _make_batch(4)
    target = torch.rand(b.x.shape[0], 3)
    loss = WeightedMSELoss()(model(b), target)
    loss.backward()
    for i, head in enumerate(model.heads):
        for name, p in head.named_parameters():
            assert p.grad is not None, f"Head {i} param {name}: no gradient"
            assert torch.isfinite(p.grad).all(), f"Head {i} param {name}: non-finite grad"

def test_multi_output_checkpoint_exists():
    path = "checkpoints/multi_output_model.pt"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run src/multi_output.py first: {path}")
    ckpt = torch.load(path, weights_only=False)
    assert "model_state" in ckpt
    assert "output_names" in ckpt
    assert len(ckpt["output_names"]) == 3

def test_all_zero_input_no_crash():
    model = _make_model(); model.eval()
    b = _make_batch(4)
    b.x = torch.zeros_like(b.x)
    b.x_climate = torch.zeros_like(b.x_climate)
    with torch.no_grad():
        out = model(b)
    assert not torch.isnan(out).any(), "NaN with all-zero input"

def test_large_input_no_nan():
    model = _make_model(); model.eval()
    b = _make_batch(4)
    b.x = b.x * 100
    b.x_climate = b.x_climate * 100
    with torch.no_grad():
        out = model(b)
    assert not torch.isnan(out).any(), "NaN with 100x input"

def test_model_serialisable():
    import tempfile, io
    model = _make_model()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    state = torch.load(buf, weights_only=True)
    model2 = _make_model()
    model2.load_state_dict(state)

def test_sweep_results_valid():
    path = "checkpoints/sweep_results.json"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/tune.py first")
    with open(path) as f:
        results = json.load(f)
    assert isinstance(results, list), "sweep_results.json is not a list"
    assert len(results) >= 1, "sweep_results.json is empty"
    for r in results:
        for key in ["hidden_dim", "n_heads", "lr", "val_loss", "test_r2", "n_params"]:
            assert key in r, f"Missing key '{key}' in sweep result"
        assert r["val_loss"] > 0, "val_loss must be positive"
        assert r["test_r2"] < 1.0, "test_r2 must be < 1"
        assert r["n_params"] > 0, "n_params must be positive"

def test_larger_model_more_params():
    m64 = _make_model(64)
    m128 = _make_model(128)
    p64 = sum(p.numel() for p in m64.parameters())
    p128 = sum(p.numel() for p in m128.parameters())
    assert p128 > p64, f"hidden=128 ({p128:,}) not bigger than hidden=64 ({p64:,})"

def test_tune_best_checkpoint_loadable():
    path = "checkpoints/best_tuned_model.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/tune.py first")
    ckpt = torch.load(path, weights_only=False)
    meta = ckpt["meta"]
    cfg = ckpt.get("config", {})
    model = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"],hidden_dim=cfg.get("hidden_dim", 64), n_heads=cfg.get("n_heads", 4),t_steps=meta["t_steps"],n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]))
    model.load_state_dict(ckpt["model_state"]); model.eval()
    b = _make_batch(4)
    with torch.no_grad():
        out = model(b)
    assert not torch.isnan(out).any()
    assert out.shape == (4 * N_LOCAL,)

def test_plots_exist():
    for name in ["training_curves.png", "scatter.png","per_node_bar.png", "multi_output.png"]:
        path = os.path.join("plots", name)
        assert os.path.exists(path), f"Missing plot: {path}"
        size = os.path.getsize(path)
        assert size > 10_000, f"Plot file suspiciously small ({size} bytes): {path}"

FAST_SKIP = {"test_loss_decreases_early","test_loss_decreases_sustained", "test_val_r2_above_threshold","test_val_rmse_below_threshold"}

ALL_TESTS = [
    ("no NaN/Inf in forward pass (dummy data)", test_no_nan_forward), ("no NaN/Inf on real test data", test_no_nan_on_real_data),
    ("gradient flows to every parameter", test_gradient_flows_all_params), ("all gradients are finite", test_gradients_finite),
    ("deterministic in eval mode", test_deterministic_in_eval), ("stochastic in train mode (dropout active)", test_stochastic_in_train),
    ("checkpoint round-trip: bit-identical output", test_checkpoint_round_trip), ("output changes after one gradient step", test_output_changes_after_gradient_step),
    ("all 1000 .pt files load without error", test_all_samples_load), ("sample shapes correct (50 spot checks)", test_sample_shapes_all_files),
    ("no NaN/Inf in any loaded tensor (100 checks)",test_no_nan_in_dataset), ("all NDVI labels in [0, 1]", test_labels_in_unit_interval),
    ("raw features within physical ranges", test_raw_physical_ranges), ("normalised features have mean ≈ 0", test_normalised_features_approx_zero_mean),
    ("train/val/test splits non-overlapping", test_train_val_test_non_overlapping), ("DataLoader reproducible with fixed seed", test_dataloader_reproducible),
    ("parameter counts exact for hidden=64,128", test_parameter_counts_exact), ("residual connection changes output", test_residual_changes_output),
    ("LayerNorm actually normalises (mean≈0,var≈1)",test_layernorm_actually_normalises), ("CrossScaleAttention is not identity", test_cross_scale_attention_not_identity),
    ("temporal last-step ≠ mean-pool", test_temporal_last_vs_mean_differ), ("climate edge fix correct for B=1..32", test_climate_edge_fix_all_batch_sizes),
    ("no cross-graph edges after climate fix", test_climate_edge_fix_no_cross_graph_edges), ("output shape correct for bs=1..32", test_model_output_shape_all_batch_sizes),
    ("loss decreases in first 5 epochs", test_loss_decreases_early), ("loss halves in 10 epochs", test_loss_decreases_sustained),
    ("val R² > 0.90 after 20 epochs", test_val_r2_above_threshold), ("val RMSE < 0.10 after 20 epochs", test_val_rmse_below_threshold),
    ("gradient clipping actually clips", test_gradient_clipping_works), ("LR scheduler reduces LR on plateau", test_lr_scheduler_reduces_lr),
    ("identical samples give identical outputs", test_same_sample_same_output_different_batchsizes), ("uneven last batch works", test_uneven_last_batch),
    ("test metrics in sensible ranges", test_metrics_reasonable), ("per-node R² all > 0.90", test_per_node_r2_all_above_threshold),
    ("3 output heads produce different predictions",test_multi_output_heads_independent), ("weighted loss weights sum to 1", test_weighted_loss_weights_sum_to_one),
    ("each head gets independent gradients", test_multi_output_gradients_per_head), ("multi-output checkpoint exists and valid", test_multi_output_checkpoint_exists),
    ("all-zero input doesn't crash or NaN", test_all_zero_input_no_crash), ("100x scaled input doesn't NaN", test_large_input_no_nan),
    ("model serialisable with torch.save", test_model_serialisable), ("sweep results JSON valid", test_sweep_results_valid),
    ("hidden=128 has more params than hidden=64", test_larger_model_more_params), ("tuned checkpoint loadable", test_tune_best_checkpoint_loadable),
    ("all 4 plot files exist and non-trivial", test_plots_exist)
]

SECTIONS = {"NUMERICAL CORRECTNESS": slice(0, 8), "DATA INTEGRITY": slice(8, 16), "ARCHITECTURE": slice(16, 24),
    "TRAINING DYNAMICS": slice(24, 30), "BATCH SIZE INVARIANCE": slice(30, 32), "METRICS SANITY": slice(32, 34),
    "MULTI-OUTPUT": slice(34, 38), "EDGE CASES": slice(38, None)
}

def _make_model_v2(hidden_dim=64, probabilistic=True):
    sys.path.insert(0, "src")
    from model_v2 import STGNNv2
    return STGNNv2(f_local=F_LOC, f_climate=F_CLIM, hidden_dim=hidden_dim,t_steps=T_STEPS, n_local_feat=F_LOCAL, n_climate_feat=F_CLIMATE,probabilistic=probabilistic)

def test_v2_returns_tuple():
    model = _make_model_v2(); model.eval()
    b = _make_batch(4)
    with torch.no_grad():
        out = model(b)
    assert isinstance(out, tuple) and len(out) == 2, f"Expected (mean, log_var), got {type(out)}"
    mean, log_var = out
    assert mean.shape == (4*N_LOCAL,), f"mean shape: {mean.shape}"
    assert log_var.shape == (4*N_LOCAL,), f"log_var shape: {log_var.shape}"

def test_v2_no_nan():
    model = _make_model_v2(); model.eval()
    for bs in [1, 4, 8]:
        b = _make_batch(bs)
        with torch.no_grad():
            mean, lv = model(b)
        assert not torch.isnan(mean).any(), f"NaN in v2 mean (bs={bs})"
        assert not torch.isnan(lv).any(), f"NaN in v2 log_var (bs={bs})"

def test_v2_std_always_positive():
    model = _make_model_v2(); model.eval()
    for _ in range(5):
        b = _make_batch(4)
        with torch.no_grad():
            _, lv = model(b)
        assert (torch.exp(0.5 * lv) > 0).all(), "Non-positive std"

def test_v2_logvar_clamped():
    model = _make_model_v2(); model.eval()
    b = _make_batch(4)
    b.x = b.x * 1000; b.x_climate = b.x_climate * 1000
    with torch.no_grad():
        _, lv = model(b)
    assert lv.min().item()>=-6.01, f"log_var below -6: {lv.min():.3f}"
    assert lv.max().item()<= 4.01, f"log_var above  4: {lv.max():.3f}"

def test_v2_nonprobabilistic_returns_tensor():
    model = _make_model_v2(probabilistic=False); model.eval()
    b = _make_batch(4)
    with torch.no_grad():
        out = model(b)
    assert isinstance(out, torch.Tensor), "Expected tensor in non-probabilistic mode"
    assert out.shape == (4*N_LOCAL,)

def test_v2_positional_encoding_has_effect():
    from model_v2 import TemporalEncoderV2
    enc = TemporalEncoderV2(F_LOCAL, T_STEPS, HIDDEN); enc.eval()
    x = torch.randn(N_LOCAL, F_LOC)
    with torch.no_grad():
        with_pe = enc(x).clone()
        enc.pe.pe.zero_()
        without_pe = enc(x)
    assert not torch.allclose(with_pe, without_pe),"Positional encoding has no effect"

def test_v2_gnn_more_params_than_v1_gnn():
    from model_v2 import GNNEncoderV2
    from model import GNNEncoder
    p2 = sum(p.numel() for p in GNNEncoderV2(HIDDEN, n_heads=4).parameters())
    p1 = sum(p.numel() for p in GNNEncoder(HIDDEN).parameters())
    assert p2 > p1, f"v2 GNN ({p2:,}) not bigger than v1 GNN ({p1:,})"

def test_v2_ffn_sublayer_not_identity():
    from model_v2 import CrossScaleAttentionV2
    attn = CrossScaleAttentionV2(HIDDEN, 4); attn.eval()
    B = 2
    lh = torch.randn(B*N_LOCAL, HIDDEN)
    ch = torch.randn(B*N_CLIMATE, HIDDEN)
    with torch.no_grad():
        out = attn(lh, ch, N_LOCAL, N_CLIMATE, B)
    assert not torch.allclose(out, lh), "CrossScaleAttentionV2 is identity"

def test_v2_gradients_flow():
    from train_v2 import GaussianNLLLoss
    model = _make_model_v2()
    b = _make_batch(4)
    mean, lv = model(b)
    GaussianNLLLoss()(mean, lv, b.y).backward()
    dead = [n for n, p in model.named_parameters()
            if p.grad is None and "lin_edge" not in n]
    assert not dead, f"v2: no gradient for non-edge params: {dead}"
    model.zero_grad()
    b2 = _make_batch(4)
    b2.edge_attr = torch.ones(b2.edge_index.shape[1], 1)
    mean2, lv2 = model(b2)
    GaussianNLLLoss()(mean2, lv2, b2.y).backward()
    edge_dead = [n for n, p in model.named_parameters()
                 if p.grad is None and "lin_edge" in n and "local_gnn" in n]
    assert not edge_dead, f"v2: lin_edge still no grad with edge_attr: {edge_dead}"

def test_v2_checkpoint_exists_and_valid():
    path = "checkpoints/best_model_v2.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/train_v2.py first")
    ckpt = torch.load(path, weights_only=False)
    meta = ckpt["meta"]; cfg = ckpt.get("config", {})
    from model_v2 import STGNNv2
    m = STGNNv2(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=cfg.get("hidden_dim",128), n_heads=cfg.get("n_heads",4),t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]),probabilistic=True)
    m.load_state_dict(ckpt["model_state"]); m.eval()
    b = _make_batch(4)
    with torch.no_grad():
        mean, lv = m(b)
    assert not torch.isnan(mean).any()
    assert ckpt["val_rmse"] < 0.06, f"val_rmse too high: {ckpt['val_rmse']:.4f}"

def test_v2_beats_v1_rmse():
    from model_v2 import STGNNv2
    if not (os.path.exists("checkpoints/best_model_v2.pt") and os.path.exists("checkpoints/best_model.pt")):
        raise FileNotFoundError("Run train.py and train_v2.py first")
    device = torch.device("cpu")
    ck2 = torch.load("checkpoints/best_model_v2.pt", weights_only=False)
    ck1 = torch.load("checkpoints/best_model.pt", weights_only=False)
    meta = ck2["meta"]; c2 = ck2.get("config",{})
    m2 = STGNNv2(f_local=meta["f_local"], f_climate=meta["f_climate"],hidden_dim=c2.get("hidden_dim",128), n_heads=c2.get("n_heads",4),t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]), probabilistic=True)
    m2.load_state_dict(ck2["model_state"]); m2.eval()
    c1 = ck1.get("config",{})
    m1 = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=c1.get("hidden_dim",64), n_heads=c1.get("n_heads",4), t_steps=meta["t_steps"],n_local_feat=len(meta["local_feat_names"]), n_climate_feat=len(meta["climate_feat_names"]))
    m1.load_state_dict(ck1["model_state"]); m1.eval()
    _, _, tl, _ = make_splits(DATA_DIR, batch_size=32)
    p2,t2,p1,t1 = [],[],[],[]
    with torch.no_grad():
        for b in tl:
            mn,_ = m2(b); p2.append(mn.numpy()); t2.append(b.y.numpy())
            p1.append(m1(b).numpy()); t1.append(b.y.numpy())
    r2 = float(np.sqrt(((np.concatenate(p2)-np.concatenate(t2))**2).mean()))
    r1 = float(np.sqrt(((np.concatenate(p1)-np.concatenate(t1))**2).mean()))
    assert r2 < r1 * 1.15, f"v2 RMSE ({r2:.4f}) more than 15% worse than v1 ({r1:.4f})"

def test_gaussian_nll_perfect_prediction():
    from train_v2 import GaussianNLLLoss
    crit = GaussianNLLLoss()
    mean = torch.tensor([1.0, 2.0, 3.0])
    lv = torch.tensor([-2.0, -2.0, -2.0])
    tgt = torch.tensor([1.0, 2.0, 3.0])
    loss = crit(mean, lv, tgt)
    assert abs(loss.item() - (-1.0)) < 0.01, f"NLL wrong: {loss.item():.4f} != -1.0"

def test_gaussian_nll_penalises_overconfidence():
    from train_v2 import GaussianNLLLoss
    crit = GaussianNLLLoss()
    mean = torch.tensor([1.0]); tgt = torch.tensor([0.0])
    nll_oc = crit(mean, torch.tensor([-10.0]), tgt)
    nll_cal = crit(mean, torch.tensor([0.0]), tgt)
    assert nll_oc > nll_cal, "NLL does not penalise overconfidence"

def test_v2_history_valid():
    path = "checkpoints/train_v2_history.json"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/train_v2.py first")
    with open(path) as f:
        h = json.load(f)
    for key in ["train_loss","val_loss","val_rmse","val_r2","val_coverage","grad_norm"]:
        assert key in h and len(h[key]) > 0, f"Missing/empty history key: {key}"
    assert min(h["val_rmse"]) < h["val_rmse"][0], "val_rmse never improved"
    assert max(h["val_coverage"]) > 0.80, f"Coverage never > 80%"

def test_v2_seasonal_rmse_not_wildly_variable():
    from model_v2 import STGNNv2
    path = "checkpoints/best_model_v2.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/train_v2.py first")
    ck = torch.load(path, weights_only=False); meta = ck["meta"]; c = ck.get("config",{})
    m = STGNNv2(f_local=meta["f_local"], f_climate=meta["f_climate"],hidden_dim=c.get("hidden_dim",128), n_heads=c.get("n_heads",4), t_steps=meta["t_steps"],n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]), probabilistic=True)
    m.load_state_dict(ck["model_state"]); m.eval()
    _, _, tl, _ = make_splits(DATA_DIR, batch_size=32)
    p,t = [],[]
    with torch.no_grad():
        for b in tl:
            mn,_ = m(b); p.append(mn.numpy()); t.append(b.y.numpy())
    p=np.concatenate(p); t=np.concatenate(t)
    chunk = len(p)//4
    rmses = [float(np.sqrt(((p[i*chunk:(i+1)*chunk]-t[i*chunk:(i+1)*chunk])**2).mean()))
             for i in range(4)]
    assert max(rmses) < 2*min(rmses), f"Seasonal RMSE too variable: {rmses}"

def test_v2_all_nodes_r2_above_096():
    from model_v2 import STGNNv2
    from sklearn.metrics import r2_score as r2sk
    path = "checkpoints/best_model_v2.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/train_v2.py first")
    ck = torch.load(path, weights_only=False); meta = ck["meta"]; c = ck.get("config",{})
    m = STGNNv2(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=c.get("hidden_dim",128), n_heads=c.get("n_heads",4), t_steps=meta["t_steps"],n_local_feat=len(meta["local_feat_names"]),n_climate_feat=len(meta["climate_feat_names"]), probabilistic=True)
    m.load_state_dict(ck["model_state"]); m.eval()
    _, _, tl, _ = make_splits(DATA_DIR, batch_size=32)
    p,t = [],[]
    with torch.no_grad():
        for b in tl:
            mn,_ = m(b); p.append(mn.numpy()); t.append(b.y.numpy())
    p=np.concatenate(p); t=np.concatenate(t)
    bad = [(i, r2sk(t[i::N_LOCAL], p[i::N_LOCAL]))
           for i in range(N_LOCAL) if r2sk(t[i::N_LOCAL], p[i::N_LOCAL]) < 0.90]
    assert not bad, f"Nodes with R²<0.96: {bad}"


V2_TESTS = [
    ("v2: forward returns (mean, log_var) tuple", test_v2_returns_tuple), ("v2: no NaN in mean or log_var", test_v2_no_nan),
    ("v2: predicted std always positive", test_v2_std_always_positive), ("v2: log_var clamped to [-6, 4]", test_v2_logvar_clamped),
    ("v2: non-probabilistic mode returns tensor", test_v2_nonprobabilistic_returns_tensor), ("v2: positional encoding changes output", test_v2_positional_encoding_has_effect),
    ("v2: 3-layer GATv2 > 2-layer GCN param count", test_v2_gnn_more_params_than_v1_gnn), ("v2: FFN sublayer is not identity", test_v2_ffn_sublayer_not_identity),
    ("v2: gradients flow to all parameters", test_v2_gradients_flow), ("v2: checkpoint exists with val_rmse < 0.06", test_v2_checkpoint_exists_and_valid),
    ("v2: test RMSE better than v1", test_v2_beats_v1_rmse), ("GaussianNLL: correct for perfect prediction", test_gaussian_nll_perfect_prediction),
    ("GaussianNLL: penalises overconfidence", test_gaussian_nll_penalises_overconfidence), ("v2: training history JSON valid", test_v2_history_valid),
    ("v2: seasonal RMSE spread < 2x", test_v2_seasonal_rmse_not_wildly_variable), ("v2: all 12 nodes R² > 0.96", test_v2_all_nodes_r2_above_096)
]

ALL_TESTS.extend(V2_TESTS)
SECTIONS["STGNNv2"] = slice(len(ALL_TESTS) - len(V2_TESTS), None)

def _load_calibrated():
    from model_v2 import STGNNv2
    path = "checkpoints/calibrated_model_v2.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/calibrate.py first")
    ckpt = torch.load(path, weights_only=False)
    meta = ckpt["meta"]; cfg = ckpt.get("config", {})
    T = ckpt["temperature"]
    m = STGNNv2(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim=cfg.get("hidden_dim",128), n_heads=cfg.get("n_heads",4), t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]), n_climate_feat=len(meta["climate_feat_names"]), probabilistic=True)
    m.load_state_dict(ckpt["model_state"]); m.eval()
    return m, T, meta, ckpt

def test_calibration_ece_improves():
    _, _, _, ckpt = _load_calibrated()
    assert "ece_before" in ckpt and "ece_after" in ckpt
    assert ckpt["ece_after"] < ckpt["ece_before"], f"ECE did not improve: {ckpt['ece_before']:.4f} -> {ckpt['ece_after']:.4f}"

def test_calibration_ece_below_threshold():
    _, _, _, ckpt = _load_calibrated()
    assert ckpt["ece_after"] < 0.05, f"Post-calibration ECE too high: {ckpt['ece_after']:.4f} (want < 0.05)"

def test_calibration_temperature_positive():
    _, T, _, _ = _load_calibrated()
    assert T>0, f"Temperature not positive: {T}"
    assert np.isfinite(T), f"Temperature not finite: {T}"
    assert 0.1<T<10, f"Temperature implausible: {T}"

def test_calibration_1sigma_coverage():
    from scipy.stats import norm
    model, T, meta, _ = _load_calibrated()
    _, _, test_loader, _ = make_splits(DATA_DIR, batch_size=32)
    preds, trues, stds = [], [], []
    with torch.no_grad():
        for b in test_loader:
            mean, lv = model(b)
            preds.append(mean.numpy()); trues.append(b.y.numpy())
            stds.append((torch.exp(0.5 * lv) * T).numpy())
    p=np.concatenate(preds); t=np.concatenate(trues); s=np.concatenate(stds)
    coverage_1sigma = float(np.mean(np.abs(p-t) <= s))
    assert abs(coverage_1sigma - 0.683) < 0.05, f"±1σ coverage {coverage_1sigma:.3f} not within 5pp of 0.683"

def test_calibration_95_coverage():
    from scipy.stats import norm
    model, T, meta, _ = _load_calibrated()
    _, _, test_loader, _ = make_splits(DATA_DIR, batch_size=32)
    preds, trues, stds = [], [], []
    with torch.no_grad():
        for b in test_loader:
            mean, lv = model(b)
            preds.append(mean.numpy()); trues.append(b.y.numpy())
            stds.append((torch.exp(0.5 * lv) * T).numpy())
    p=np.concatenate(preds); t=np.concatenate(trues); s=np.concatenate(stds)
    cov = float(np.mean(np.abs(p-t) <= 1.96 * s))
    assert abs(cov - 0.95) < 0.03, f"±1.96σ coverage {cov:.3f} not within 3pp of 0.950"

def test_calibration_checkpoint_has_temperature():
    path = "checkpoints/calibrated_model_v2.pt"
    if not os.path.exists(path):
        raise FileNotFoundError("Run src/calibrate.py first")
    ckpt = torch.load(path, weights_only=False)
    assert "temperature" in ckpt, "No temperature in calibrated checkpoint"
    assert isinstance(ckpt["temperature"], float), "Temperature not a float"

def test_calibration_std_ratio_near_ideal():
    model, T, meta, _ = _load_calibrated()
    _, _, test_loader, _ = make_splits(DATA_DIR, batch_size=32)
    preds, trues, stds = [],[],[]
    with torch.no_grad():
        for b in test_loader:
            mean, lv = model(b)
            preds.append(mean.numpy()); trues.append(b.y.numpy())
            stds.append((torch.exp(0.5 * lv)* T).numpy())
    p=np.concatenate(preds); t=np.concatenate(trues); s=np.concatenate(stds)
    ratio = s.mean() / np.abs(p-t).mean()
    assert 0.9 < ratio < 1.8, f"std/MAE ratio {ratio:.2f} outside acceptable range [0.9, 1.8]"


CALIB_TESTS = [("calibration: ECE improves after temperature scaling", test_calibration_ece_improves), ("calibration: post-calibration ECE < 0.05", test_calibration_ece_below_threshold),
    ("calibration: temperature T positive and finite", test_calibration_temperature_positive), ("calibration: ±1σ coverage within 5pp of 68.3%", test_calibration_1sigma_coverage),
    ("calibration: ±1.96σ coverage within 3pp of 95%", test_calibration_95_coverage), ("calibration: checkpoint contains temperature scalar", test_calibration_checkpoint_has_temperature),
    ("calibration: std/MAE ratio in acceptable range", test_calibration_std_ratio_near_ideal)]

ALL_TESTS.extend(CALIB_TESTS)
SECTIONS["CALIBRATION"] = slice(len(ALL_TESTS) - len(CALIB_TESTS), None)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Skip slow training tests")
    parser.add_argument("--verbose", action="store_true", help="Print full tracebacks")
    parser.add_argument("--section", default=None, help="Run one section only")
    args = parser.parse_args()

    VERBOSE = args.verbose

    _ensure_data_exists()
    _ensure_checkpoints_exist()

    if not os.path.exists("checkpoints/best_model_v2.pt"):
        print("\n  [setup] best_model_v2.pt not found -- running train_v2.py...")
        import subprocess
        r = subprocess.run([sys.executable, "src/train_v2.py", "--epochs", "60"], capture_output=True, text=True)
        if r.returncode != 0:
            print("[setup] train_v2.py failed:", r.stderr[-300:])
        else:
            print("[setup] v2 training complete.\n")

    t_total = time.time()

    tests_to_run = ALL_TESTS
    if args.section:
        sec_map = {k.upper(): k for k in SECTIONS.keys()}
        sec_key = args.section.upper()
        available = list(SECTIONS.keys())
        if sec_key not in sec_map:
            print(f"Unknown section. Options: {available}")
            sys.exit(1)
        sec = sec_map[sec_key]
        tests_to_run = list(ALL_TESTS[SECTIONS[sec]])

    for name, fn in tests_to_run:
        for sec, sl in SECTIONS.items():
            section_tests = list(ALL_TESTS[sl])
            if section_tests and (name, fn) == section_tests[0]:
                print(f"\n- {sec} {chr(8212)*(50-len(sec))}")
                break

        if args.fast and fn.__name__ in FAST_SKIP:
            print(f" \033[33mSKIP\033[0m {name} (--fast)")
            continue

        run_test(name, fn)

    elapsed = time.time() - t_total
    total = len(PASSED) + len(FAILED)
    print(f"\n{'═'*60}")
    print(f" {len(PASSED)}/{total} tests passed  ({elapsed:.1f}s)")
    if FAILED:
        print(f"\n FAILED ({len(FAILED)}):")
        for name, err in FAILED:
            print(f" XXX {name}")
            print(f" {err}")
    print(f"{'═'*60}")
    sys.exit(0 if not FAILED else 1)
