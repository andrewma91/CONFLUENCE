import argparse
import sys
sys.path.insert(0, "src")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

from dataset import make_splits
from baselines import LocalOnlyGCN, train_torch_baseline


def build_single_graph_edges(n_nodes, n_edges, mode, rng):
    if mode == "random":
        src, dst = [], []
        seen = set()
        while len(src) < n_edges:
            i = int(rng.integers(0, n_nodes))
            j = int(rng.integers(0, n_nodes))
            if i == j or (i, j) in seen:
                continue
            seen.add((i, j))
            src.append(i); dst.append(j)
        return np.array([src, dst])
    elif mode == "complete":
        pairs = [(i, j) for i in range(n_nodes) for j in range(n_nodes) if i != j]
        return np.array(list(zip(*pairs)))
    elif mode == "empty":
        idx = list(range(n_nodes))
        return np.array([idx, idx])
    else:
        raise ValueError(mode)


def _batched_edges(base_edges, n_nodes, n_graphs, device):
    blocks = []
    base = torch.tensor(base_edges, dtype=torch.long)
    for g in range(n_graphs):
        blocks.append(base+g*n_nodes)
    return torch.cat(blocks, dim=1).to(device)


class EdgeRewiredGCN(nn.Module):
    def __init__(self, n_local_feat, t_steps, hidden, mode, n_nodes, n_edges, seed):
        super().__init__()
        self.inner = LocalOnlyGCN(n_local_feat, t_steps, hidden=hidden)
        self.mode = mode
        self.n_nodes = n_nodes
        if mode!="geographic":
            rng = np.random.default_rng(seed)
            edges = build_single_graph_edges(n_nodes, n_edges, mode, rng)
            self.register_buffer("fixed_edges",torch.tensor(edges,dtype=torch.long))
        else:
            self.fixed_edges = None

    def forward(self, batch):
        if self.mode == "geographic":
            return self.inner(batch)
        n_graphs = batch.num_graphs
        edge_index = _batched_edges(
            self.fixed_edges.cpu().numpy(), self.n_nodes, n_graphs,batch.x.device)
        batch = batch.clone()
        batch.edge_index = edge_index
        return self.inner(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed_real_era5_v4")
    ap.add_argument("--hidden_dim", type=int, default=256,help="Match GCN-local config search selected.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(15)))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Random-graph control: {len(args.seeds)} seeds, hidden={args.hidden_dim}\n")

    modes = ["geographic", "random", "complete", "empty"]
    results = {m: [] for m in modes}
    n_edges = None

    for seed in args.seeds:
        print(f"--- seed {seed} ---")
        for mode in modes:
            torch.manual_seed(seed)
            train_loader, val_loader, test_loader, meta = make_splits(args.data_dir, batch_size=32,seed=seed,split_mode="temporal")
            n_local_feat = len(meta["local_feat_names"])
            t_steps = meta["t_steps"]
            n_nodes = meta["n_local"]
            if n_edges is None:
                n_edges = meta["n_local_edges"]

            torch.manual_seed(seed)
            model = EdgeRewiredGCN(n_local_feat, t_steps, args.hidden_dim, mode, n_nodes, n_edges, seed)
            rmse, mae, r2, n_params = train_torch_baseline(model, train_loader, val_loader, test_loader, device, n_local_feat, t_steps, is_lstm=False)
            results[mode].append(rmse)
            print(f"{mode:11s} RMSE={rmse:.4f}  R2={r2:.3f}")

    print(f"\n{'='*70}")
    print(f"random graph control - {len(args.seeds)} seeds, hidden={args.hidden_dim}")
    print(f"{'='*70}")
    print(f"{'Edge condition':<16}{'RMSE (mean+/-std)':>24}")
    print("-" * 70)
    for m in modes:
        a = np.array(results[m])
        print(f"{m:<16}{a.mean():>14.4f} +/-{a.std(ddof=0):<7.4f}")
    print("-" * 70)

    from scipy import stats
    geo = np.array(results["geographic"])
    print("\nPaired t-tests vs. geographic graph:")
    for m in ["random", "complete", "empty"]:
        a = np.array(results[m])
        t, p = stats.ttest_rel(geo, a)
        wins = int((a > geo).sum())
        verdict = "geographic BETTER" if (p < .05 and t < 0) else ("geographic WORSE" if (p < .05 and t > 0) else "no sig. difference")
        print(f"geographic vs {m:10s} t={t:+6.2f}  p={p:.4f}" f"geographic wins {wins}/{len(geo)}  -> {verdict}")
      
if __name__ == "__main__":
    main()
