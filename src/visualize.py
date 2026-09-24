import os
import sys
import json
import argparse
sys.path.insert(0, "src")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import r2_score

from dataset import make_splits
from model import STGNN

TEAL = "#1D9E75"
BLUE = "#185FA5"
AMBER = "#BA7517"
CORAL = "#993C1D"
GRAY = "#6B6B68"
BG = "#F9F9F7"

NODE_NAMES = ["Savage R", "N Branch\nPtmac", "Cacapon R", "Conocoheague", "Shenandoah","N Fork\nShndh", "Monocacy R","Seneca Cr", "Chain Br", "Rock Cr", "Anacostia R","Occoquan Cr"]

def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#CCCCCA")
    ax.tick_params(colors="#444442", labelsize=9)
    if title:  ax.set_title(title, fontsize=11, fontweight="semibold", pad=8, color="#222220")
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color="#444442")
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color="#444442")


def plot_training_curves(sweep_path="checkpoints/sweep_results.json", base_ckpt="checkpoints/best_model.pt", out="plots/training_curves.png"):
    from dataset import make_splits
    from model import STGNN

    device = torch.device("cpu")
    train_loader, val_loader, _, meta = make_splits("data/processed", batch_size=32)

    model = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], t_steps=meta["t_steps"], n_local_feat=len(meta["local_feat_names"]), n_climate_feat=len(meta["climate_feat_names"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = torch.nn.MSELoss()

    train_losses, val_losses, val_r2s = [], [], []
    N_EPOCHS = 40

    print("Collecting training curves (40 epochs)...")
    for epoch in range(N_EPOCHS):
        model.train()
        tl = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item()
        train_losses.append(tl / len(train_loader))

        model.eval()
        vl, preds, trues = 0.0, [], []
        with torch.no_grad():
            for batch in val_loader:
                p = model(batch)
                vl += criterion(p, batch.y).item()
                preds.append(p.numpy()); trues.append(batch.y.numpy())
        val_losses.append(vl / len(val_loader))
        val_r2s.append(r2_score(np.concatenate(trues), np.concatenate(preds)))

    epochs = range(1, N_EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), facecolor="white")
    fig.suptitle("Training Curves", fontsize=13, fontweight="bold", color="#222220")

    ax1.plot(epochs, train_losses, color=BLUE, lw=2, label="Train loss")
    ax1.plot(epochs, val_losses, color=TEAL, lw=2, label="Val loss", linestyle="--")
    ax1.fill_between(epochs, train_losses, alpha=0.08, color=BLUE)
    ax1.fill_between(epochs, val_losses, alpha=0.08, color=TEAL)
    _style_ax(ax1, "MSE Loss over epochs", "Epoch", "MSE Loss")
    ax1.legend(fontsize=9, framealpha=0.7)

    ax2.plot(epochs, val_r2s, color=CORAL, lw=2, label="Val R²")
    ax2.axhline(max(val_r2s), color=AMBER, lw=1, linestyle=":", label=f"Peak R²={max(val_r2s):.4f}")
    ax2.fill_between(epochs, val_r2s, alpha=0.10, color=CORAL)
    _style_ax(ax2, "Validation R² over epochs", "Epoch", "R²")
    ax2.set_ylim(0.88, 1.0)
    ax2.legend(fontsize=9, framealpha=0.7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f" Saved: {out}")

def plot_scatter(checkpoint_path, out="plots/scatter.png"):
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    meta = ckpt["meta"]
    cfg = ckpt.get("config", {})

    model = STGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim = cfg.get("hidden_dim", 64), n_heads = cfg.get("n_heads", 4), t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, _, test_loader, _ = make_splits("data/processed", batch_size=32)
    preds, trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            preds.append(model(batch).numpy())
            trues.append(batch.y.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    rmse = float(np.sqrt(((preds-trues)**2).mean()))
    r2 = float(r2_score(trues, preds))

    fig, ax = plt.subplots(figsize=(6, 6), facecolor="white")
    ax.scatter(trues, preds, alpha=0.25, s=6, color=TEAL, rasterized=True)

    lo, hi = min(trues.min(), preds.min()), max(trues.max(), preds.max())
    ax.plot([lo, hi], [lo, hi], color=AMBER, lw=1.5, linestyle="--", label="Perfect fit")

    m, b = np.polyfit(trues, preds, 1)
    xs = np.linspace(lo, hi, 100)
    ax.plot(xs, m*xs + b, color=CORAL, lw=1.5, label=f"Fit (slope={m:.3f})")

    _style_ax(ax, "Predicted vs Actual NDVI (test set)", "Actual NDVI", "Predicted NDVI")
    ax.text(0.05, 0.92, f"RMSE = {rmse:.4f}\nR² = {r2:.4f}", transform=ax.transAxes, fontsize=10, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor="#CCCCCA"))
    ax.legend(fontsize=9, framealpha=0.7)
    ax.set_xlim(lo-0.02, hi+0.02)
    ax.set_ylim(lo-0.02, hi+0.02)
    ax.set_aspect("equal")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f" Saved: {out}")
    return preds, trues

def plot_per_node(preds, trues, n_local=12, out="plots/per_node_bar.png"):
    node_rmse, node_r2 = [], []
    for i in range(n_local):
        p_i = preds[i::n_local]
        t_i = trues[i::n_local]
        node_rmse.append(float(np.sqrt(((p_i - t_i)**2).mean())))
        node_r2.append(float(r2_score(t_i, p_i)))

    x = np.arange(n_local)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), facecolor="white")
    fig.suptitle("Per-node Model Performance-12 Potomac Watershed Gauges", fontsize=12, fontweight="bold", color="#222220")

    bars1 = ax1.bar(x, node_rmse, color=CORAL, alpha=0.85, width=0.6, zorder=2)
    ax1.axhline(np.mean(node_rmse), color=AMBER, lw=1.5, linestyle="--", label=f"Mean RMSE = {np.mean(node_rmse):.4f}")
    ax1.bar_label(bars1, fmt="%.4f", fontsize=7.5, color="#444442", padding=2)
    _style_ax(ax1, "RMSE per node (lower = better)", "", "RMSE (NDVI units)")
    ax1.set_xticks(x); ax1.set_xticklabels(NODE_NAMES, fontsize=8)
    ax1.set_ylim(0, max(node_rmse) * 1.22)
    ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3, zorder=0)

    bars2 = ax2.bar(x, node_r2, color=TEAL, alpha=0.85, width=0.6, zorder=2)
    ax2.axhline(np.mean(node_r2), color=AMBER, lw=1.5, linestyle="--", label=f"Mean R² = {np.mean(node_r2):.4f}")
    ax2.bar_label(bars2, fmt="%.4f", fontsize=7.5, color="#444442", padding=2)
    _style_ax(ax2, "R² per node (higher = better)", "Gauge site", "R²")
    ax2.set_xticks(x); ax2.set_xticklabels(NODE_NAMES, fontsize=8)
    ax2.set_ylim(0.95, 1.0)
    ax2.legend(fontsize=9); ax2.grid(axis="y", alpha=0.3, zorder=0)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f" Saved: {out}")


def plot_multi_output(checkpoint_path="checkpoints/multi_output_model.pt", out="plots/multi_output.png"):
    if not os.path.exists(checkpoint_path):
        print(f" Skipping multi-output plot (no checkpoint at {checkpoint_path})")
        return

    from multi_output import MultiOutputSTGNN, make_multi_target_batch

    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    meta = ckpt["meta"]
    cfg = ckpt.get("config", {})

    model = MultiOutputSTGNN(f_local=meta["f_local"], f_climate=meta["f_climate"], hidden_dim = cfg.get("hidden_dim", 64), t_steps = meta["t_steps"], n_local_feat = len(meta["local_feat_names"]), n_climate_feat = len(meta["climate_feat_names"]), n_outputs = cfg.get("n_outputs", 3))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, _, test_loader, _ = make_splits("data/processed", batch_size=32)
    output_names = ckpt.get("output_names", ["NDVI", "Streamflow", "SoilMoisture"])

    all_preds = [[] for _ in range(3)]
    all_trues = [[] for _ in range(3)]
    with torch.no_grad():
        for batch in test_loader:
            target = make_multi_target_batch(batch, meta)
            pred = model(batch)
            for i in range(3):
                all_preds[i].append(pred[:, i].numpy())
                all_trues[i].append(target[:, i].numpy())

    r2s = [r2_score(np.concatenate(all_trues[i]), np.concatenate(all_preds[i])) for i in range(3)]
    rmses = [float(np.sqrt(((np.concatenate(all_preds[i])-np.concatenate(all_trues[i]))**2).mean()))
             for i in range(3)
            ]

    colors = [TEAL, BLUE, CORAL]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor="white")
    fig.suptitle("Multi-output ST-GNN: Predicted vs Actual (test set)", fontsize=12, fontweight="bold", color="#222220")

    for i, (ax, name, color) in enumerate(zip(axes, output_names, colors)):
        p = np.concatenate(all_preds[i])
        t = np.concatenate(all_trues[i])
        ax.scatter(t, p, alpha=0.2, s=5, color=color, rasterized=True)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo,hi],[lo,hi], color=AMBER, lw=1.5, linestyle="--")
        _style_ax(ax, name, "Actual", "Predicted")
        ax.text(0.05, 0.93, f"R²={r2s[i]:.4f}\nRMSE={rmses[i]:.4f}", transform=ax.transAxes, fontsize=9, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor="#CCCCCA"))
        ax.set_aspect("equal")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f" Saved: {out}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    args = parser.parse_args()

    os.makedirs("plots", exist_ok=True)
    print("Generating plots...\n")

    print("1/4 Training curves")
    plot_training_curves(out="plots/training_curves.png")

    print("2/4 Scatter: predicted vs actual")
    preds, trues = plot_scatter(args.checkpoint, out="plots/scatter.png")

    print("3/4 Per-node bar chart")
    plot_per_node(preds, trues, out="plots/per_node_bar.png")

    print("4/4 Multi-output comparison")
    plot_multi_output(out="plots/multi_output.png")

    print("\nAll plots saved to plots/")
    print("plots/training_curves.png")
    print("plots/scatter.png")
    print("plots/per_node_bar.png")
    print("plots/multi_output.png")


if __name__ == "__main__":
    main()
