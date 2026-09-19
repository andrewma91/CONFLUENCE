import argparse
import os
import sys
sys.path.insert(0, "src")
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from dataset import make_splits
from model import STGNN
NDVI_FEAT_IDX = 2

def unpack_local(batch, n_local_feat, t_steps):
    N = batch.x.shape[0]
    return batch.x.view(N, n_local_feat, t_steps)
  
def metrics(preds, trues):
    preds, trues = np.asarray(preds), np.asarray(trues)
    rmse = float(np.sqrt(((preds - trues) ** 2).mean()))
    mae = float(np.abs(preds - trues).mean())
    r2 = float(r2_score(trues, preds))
    return rmse, mae, r2

def run_persistence(test_loader, n_local_feat, t_steps):
    raise NotImplementedError 
  
def fit_ndvi_rescale(train_loader, n_local_feat, t_steps):
    xs, ys = [], []
    for batch in train_loader:
        xl = unpack_local(batch, n_local_feat, t_steps)
        xs.append(xl[:, NDVI_FEAT_IDX, -1].numpy())
        ys.append(batch.y.numpy())
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)

def run_persistence_fitted(train_loader, test_loader, n_local_feat, t_steps):
    a, b = fit_ndvi_rescale(train_loader, n_local_feat, t_steps)
    preds, trues = [], []
    for batch in test_loader:
        xl = unpack_local(batch, n_local_feat, t_steps)
        preds.append(a * xl[:, NDVI_FEAT_IDX, -1].numpy() + b)
        trues.append(batch.y.numpy())
    return metrics(np.concatenate(preds), np.concatenate(trues))

def run_climatology(train_loader, test_loader):
    sums, counts = None, None
    for batch in train_loader:
        y = batch.y.numpy()
        B = batch.num_graphs
        n_local = y.shape[0] // B
        y = y.reshape(B, n_local)
        if sums is None:
            sums, counts = np.zeros(n_local), 0
        sums += y.sum(axis=0)
        counts += B
    node_mean = sums/counts

    preds, trues = [], []
    for batch in test_loader:
        B = batch.num_graphs
        n_local = batch.y.shape[0] // B
        preds.append(np.tile(node_mean, B))
        trues.append(batch.y.numpy())
    return metrics(np.concatenate(preds), np.concatenate(trues))

# PENDING

if __name__ == "__main__":
    main()
