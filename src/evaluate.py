import os
import sys
import argparse
sys.path.insert(0, "src")

import torch
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error

from dataset import make_splits
from model import STGNN

NODE_NAMES = ["Savage R", "N Branch Ptmac", "Cacapon R", "Conocoheague", "Shenandoah", "N Fork Shndh", "Monocacy R", "Seneca Cr", "Ptmac Chain Br","Rock Cr", "Anacostia R", "Occoquan Cr"]


def load_model_from_checkpoint(checkpoint_path: str, device):
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    meta = ckpt["meta"]

    model = STGNN(f_local = meta["f_local"], f_climate = meta["f_climate"], hidden_dim = ckpt["config"].get("hidden_dim", 64), n_heads = ckpt["config"].get("n_heads", 4),
                  t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint: epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.6f}")
    return model, meta, ckpt


@torch.no_grad()
def collect_predictions(model, loader, device, n_local: int = 12):
    all_preds, all_trues = [], []
    for batch in loader:
        batch = batch.to(device)
        p = model(batch)
        all_preds.append(p.cpu().numpy())
        all_trues.append(batch.y.cpu().numpy())
    return np.concatenate(all_preds), np.concatenate(all_trues)


def print_overall_metrics(preds, trues):
    rmse = float(np.sqrt(((preds - trues) ** 2).mean()))
    mae = float(mean_absolute_error(trues, preds))
    r2 = float(r2_score(trues, preds))
    bias = float((preds - trues).mean())

    print("\n Overall test metrics")
    print(f"RMSE: {rmse:.4f} (NDVI units)")
    print(f"MAE: {mae:.4f} (NDVI units)")
    print(f"R²: {r2:.4f}")
    print(f"Bias: {bias:+.4f} (positive = over-prediction)")
    return rmse, mae, r2


def print_per_node_metrics(preds, trues, node_names, n_local: int = 12):
    print("\n Per-node metrics")
    print(f"{'Node':<18} {'RMSE':>6} {'MAE':>6} {'R²':>6}")
    print(f"{'-'*18} {'-'*6} {'-'*6} {'-'*6}")

    node_rmse, node_r2 = [], []
    for i in range(n_local):
        p_i = preds[i::n_local]
        t_i = trues[i::n_local]
        r = float(np.sqrt(((p_i - t_i)**2).mean()))
        m = float(mean_absolute_error(t_i, p_i))
        r2 = float(r2_score(t_i, p_i))
        node_rmse.append(r)
        node_r2.append(r2)
        name = node_names[i] if i < len(node_names) else f"Node {i}"
        print(f" {name:<18} {r:>6.4f} {m:>6.4f} {r2:>6.4f}")

    print(f" {'─'*18} {'─'*6} {'─'*6} {'─'*6}")
    print(f" {'Mean':<18} {np.mean(node_rmse):>6.4f} {'':>6} {np.mean(node_r2):>6.4f}")
    return node_rmse, node_r2


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained ST-GNN")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt", help="Path to checkpoint file")
    parser.add_argument("--data_dir", default="data/processed", help="Path to processed dataset")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Run src/train.py first.")
        sys.exit(1)

    model, meta, ckpt = load_model_from_checkpoint(args.checkpoint, device)

    _, _, test_loader, _ = make_splits(args.data_dir, batch_size=args.batch_size)

    n_local = meta["n_local"]
    preds, trues = collect_predictions(model, test_loader, device, n_local)

    print_overall_metrics(preds, trues)
    print_per_node_metrics(preds, trues, NODE_NAMES, n_local)

    print("\n Prediction range check")
    print(f" Pred min={preds.min():.3f} max={preds.max():.3f}" f"mean={preds.mean():.3f}  std={preds.std():.3f}")
    print(f" True min={trues.min():.3f} max={trues.max():.3f}" f"mean={trues.mean():.3f}  std={trues.std():.3f}")

    print()

if __name__ == "__main__":
    main()
