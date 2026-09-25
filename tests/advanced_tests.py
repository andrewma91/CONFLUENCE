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
