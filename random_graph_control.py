import argparse
import sys
sys.path.insert(0, "src")

import numpy as np
import torch
import torch.nn as nn

from dataset import make_splits
from baselines import LocalOnlyGCN, train_torch_baseline


def build_single_graph_edges(n_nodes, e_target, mode, rng):
    if mode == "random":
        all_pairs = [(i, j) for i in range(n_nodes) for j in range(n_nodes) if i != j]
        if e_target > len(all_pairs):
            raise ValueError(f"Requested {e_target} edges but only {len(all_pairs)} non-self-loop " f"directed edges exist for {n_nodes} nodes.")
        pick = rng.choice(len(all_pairs), size=e_target, replace=False)
        src=[all_pairs[k][0] for k in pick]
        dst=[all_pairs[k][1] for k in pick]
        return np.array([src, dst], dtype=np.int64)

    if mode == "complete":
        pairs = [(i, j) for i in range(n_nodes) for j in range(n_nodes) if i != j]
        return np.array(list(zip(*pairs)), dtype=np.int64)

    if mode == "empty":
        idx = np.arange(n_nodes, dtype=np.int64)
        return np.stack([idx, idx])

    raise ValueError(mode)


class EdgeRewiredGCN(nn.Module):
    def __init__(self,n_local_feat, t_steps,hidden,mode,n_nodes, e_per_graph, seed):
        super().__init__()
        self.inner = LocalOnlyGCN(n_local_feat, t_steps, hidden=hidden)
        self.mode = mode
        self.n_nodes = n_nodes

        if mode == "geographic":
            self.register_buffer("base_edges", torch.empty(2, 0, dtype=torch.long))
        else:
            rng= np.random.default_rng(seed)
            blk = build_single_graph_edges(n_nodes, e_per_graph, mode, rng)
            self.register_buffer("base_edges", torch.as_tensor(blk, dtype=torch.long))

    def _batched_edges(self, n_graphs, device):
        blk = self.base_edges.to(device)
        offsets = (torch.arange(n_graphs, device=device) * self.n_nodes)
        tiled = blk.unsqueeze(0).repeat(n_graphs, 1, 1)
        tiled =tiled + offsets.view(-1, 1, 1)
        return tiled.permute(1, 0, 2).reshape(2, -1)

    def forward(self, batch):
        if self.mode != "geographic":
            n_graphs = batch.num_graphs
            batch = batch.clone()
            batch.edge_index = self._batched_edges(n_graphs, batch.x.device)
        return self.inner(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed_real_era5_v4")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(15)))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Random-graph control: {len(args.seeds)} seeds, hidden={args.hidden_dim}\n")

    modes = ["geographic", "random", "complete", "empty"]
    results = {m: [] for m in modes}
    edge_counts = {}

    for seed in args.seeds:
        print(f"seed {seed}")
        for mode in modes:
            torch.manual_seed(seed)
            train_loader, val_loader, test_loader, meta = make_splits(args.data_dir, batch_size=32, seed=seed, split_mode="temporal")
            n_local_feat = len(meta["local_feat_names"])
            t_steps = meta["t_steps"]
            n_nodes = meta["n_local"]
            probe = next(iter(train_loader))
            e_per_graph = probe.edge_index.shape[1]// probe.num_graphs
            edge_counts.setdefault(mode, e_per_graph if mode == "random"
                                    else (n_nodes * (n_nodes - 1) if mode == "complete"
                                          else (n_nodes if mode == "empty" else e_per_graph)))

            torch.manual_seed(seed)
            model = EdgeRewiredGCN(n_local_feat, t_steps, args.hidden_dim, mode, n_nodes, e_per_graph, seed)
            rmse, mae, r2, n_params =train_torch_baseline(model, train_loader, val_loader, test_loader, device, n_local_feat, t_steps, False)
            results[mode].append(rmse)
            print(f"{mode:11s} RMSE={rmse:.4f}  R2={r2:.3f}")

    print(f"\n{'='*74}")
    print(f"Random-graph control {len(args.seeds)} seeds, hidden={args.hidden_dim}")
    print(f"{'='*74}")
    print(f"{'Edge condition':<16}{'edges/graph':>13}{'RMSE (mean+/-std)':>26}")
    print("-" * 74)
    for m in modes:
        a = np.array(results[m])
        print(f"{m:<16}{edge_counts.get(m,'?'):>13}{a.mean():>16.4f} +/-{a.std(ddof=0):<8.4f}")
    print("-" * 74)

    from scipy import stats
    geo = np.array(results["geographic"])
    print("\nPaired t-tests vs. geographic graph:")
    for m in ["random", "complete", "empty"]:
        a = np.array(results[m])
        t, p = stats.ttest_rel(geo, a)
        geo_wins = int((a > geo).sum())
        if p < .05 and t < 0:
            verdict = "geographic better"
        elif p < .05 and t > 0:
            verdict = "geographic worse"
        else:
            verdict = "no sig. difference"
        print(f"  geographic vs {m:10s} t={t:+6.2f}  p={p:.4f}  " f"geographic wins {geo_wins}/{len(geo)}  -> {verdict}")

if __name__ == "__main__":
    main()
