import os, sys, json
sys.path.insert(0, "src")

import numpy as np
import torch
from sklearn.metrics import r2_score, mean_absolute_error
from scipy import stats

from dataset import make_splits
from model_v2 import STGNNv2
from model import STGNN

NODE_NAMES = ["Savage R", "N Branch Ptmac", "Cacapon R", "Conocoheague", "Shenandoah", "N Fork Shndh", "Monocacy R", "Seneca Cr", "Ptmac Chain Br","Rock Cr", "Anacostia R", "Occoquan Cr"]

def bootstrap_ci(preds, trues, metric_fn, n_boot=1000, ci=0.95):
    rng = np.random.RandomState(42)
    n = len(preds)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        scores.append(metric_fn(preds[idx], trues[idx]))
    alpha = (1-ci)/2
    return (metric_fn(preds, trues),np.percentile(scores, 100*alpha), np.percentile(scores, 100*(1-alpha)))

def load_v2(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    meta = ckpt["meta"]
    cfg = ckpt.get("config", {})
    model = STGNNv2(f_local = meta["f_local"], f_climate = meta["f_climate"], hidden_dim = cfg.get("hidden_dim", 128), n_heads = cfg.get("n_heads", 4), t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]), probabilistic = True)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    return model.to(device), meta, ckpt

def load_v1(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    meta = ckpt["meta"]
    cfg = ckpt.get("config", {})
    model = STGNN(f_local = meta["f_local"], f_climate = meta["f_climate"], hidden_dim = cfg.get("hidden_dim", 64), n_heads = cfg.get("n_heads", 4), t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]))
    model.load_state_dict(ckpt["model_state"]); model.eval()
    return model.to(device), meta, ckpt


@torch.no_grad()
def collect_v2(model, loader, device):
    preds, trues, stds = [], [], []
    for batch in loader:
        batch = batch.to(device)
        mean, log_var = model(batch)
        preds.append(mean.cpu().numpy())
        trues.append(batch.y.cpu().numpy())
        stds.append(torch.exp(0.5 * log_var).cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues), np.concatenate(stds)

@torch.no_grad()
def collect_v1(model, loader, device):
    preds, trues = [], []
    for batch in loader:
        batch = batch.to(device)
        preds.append(model(batch).cpu().numpy())
        trues.append(batch.y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues)

def print_overall(preds, trues, label=""):
    rmse_est, rmse_lo, rmse_hi = bootstrap_ci(preds,trues,lambda p,t: np.sqrt(((p-t)**2).mean()))
    r2_est, r2_lo, r2_hi = bootstrap_ci(preds, trues, r2_score)
    mae_est = mean_absolute_error(trues, preds)
    bias = float((preds-trues).mean())
  
    return rmse_est, r2_est


def print_per_node(preds, trues, n_local=12):
    print(f"\n Per-node metrics {'─'*38}")
    print(f"{'Node':<18} {'RMSE':>6} {'MAE':>6} {'R²':>6}")
    print(f"{'-'*18} {'-'*6} {'-'*6} {'-'*6}")
    for i in range(n_local):
        p_i = preds[i::n_local]; t_i = trues[i::n_local]
        r = float(np.sqrt(((p_i-t_i)**2).mean()))
        m = float(mean_absolute_error(t_i, p_i))
        r2 = float(r2_score(t_i, p_i))
        name = NODE_NAMES[i] if i < len(NODE_NAMES) else f"Node {i}"
        print(f"{name:<18} {r:>6.4f} {m:>6.4f} {r2:>6.4f}")


def print_seasonal(preds, trues, n_local=12, n_samples_total=150):
    print(f"\n Seasonal breakdown (approximate) {'─'*22}")
    n_per_season = n_samples_total*n_local // 4
    season_names = ["Winter (Q1)", "Spring (Q2)", "Summer (Q3)", "Autumn (Q4)"]
    total_nodes = len(preds)
    chunk = total_nodes // 4

    print(f"{'Season':<14} {'RMSE':>6} {'R²':>6} {'Bias':>7}")
    print(f"{'-'*14} {'-'*6} {'-'*6} {'-'*7}")
    for i, name in enumerate(season_names):
        sl = slice(i*chunk, (i+1)*chunk)
        p = preds[sl]; t = trues[sl]
        if len(p) < 10: continue
        r = float(np.sqrt(((p-t)**2).mean()))
        r2 = float(r2_score(t, p))
        b = float((p-t).mean())

def print_calibration(preds, trues, stds):
    print(f"\n Uncertainty calibration {'─'*31}")
    errors = np.abs(preds - trues)
    print(f"{'Interval':<12} {'Expected':>9} {'Actual':>7} {'Calibrated?':>11}")
    print(f"{'-'*12} {'-'*9} {'-'*7} {'-'*11}")
    for n_sigma, expected in [(1, 0.683), (1.96, 0.950), (2, 0.954), (3, 0.997)]:
        actual = float(np.mean(errors <= n_sigma * stds))
        ok = "✓" if abs(actual - expected) < 0.05 else "✗ (off)"
      
    ratio = stds.mean() / (errors.std() + 1e-8)


def print_error_distribution(preds, trues):
    errors = preds-trues


def print_comparison(v1_rmse, v1_r2, v2_rmse, v2_r2, v2_params, v1_params=65153):
    pct = (v1_rmse-v2_rmse)/v1_rmse*100

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v2_path = "checkpoints/best_model_v2.pt"
    v1_path = "checkpoints/best_model.pt"

    if not os.path.exists(v2_path):
        print(f"Run src/train_v2.py first."); return

    print("Loading models...")
    model_v2, meta, ckpt_v2 = load_v2(v2_path, device)
    v2_params = sum(p.numel() for p in model_v2.parameters())
    print(f"  v2: {v2_params:,} params  epoch {ckpt_v2['epoch']}")

    _, _, test_loader, _ = make_splits(meta["data_dir"] if "data_dir" in meta
                                       else "data/processed", batch_size=32)

    print("\nCollecting predictions...")
    pv2, tv2, sv2 = collect_v2(model_v2, test_loader, device)

    v2_rmse, v2_r2 = print_overall(pv2, tv2, label="(STGNNv2)")
    print_per_node(pv2, tv2)
    print_seasonal(pv2, tv2, n_samples_total=len(test_loader.dataset))
    print_calibration(pv2, tv2, sv2)
    print_error_distribution(pv2, tv2)

    if os.path.exists(v1_path):
        model_v1, meta_v1, _ = load_v1(v1_path, device)
        pv1, tv1 = collect_v1(model_v1, test_loader, device)
        v1_rmse, v1_r2 = print_overall(pv1, tv1, label="(STGNNv1)")
        print_comparison(v1_rmse, v1_r2, v2_rmse, v2_r2, v2_params)
    print()


if __name__ == "__main__":
    main()
