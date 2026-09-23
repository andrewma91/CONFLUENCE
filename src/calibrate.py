import os, sys, json
sys.path.insert(0, 'src')

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from model_v2 import STGNNv2
from dataset import make_splits


def collect_predictions(model, loader, device):
    preds, trues, log_vars = [], [], []
    model.eval()
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            mean, lv = model(b)
            preds.append(mean.cpu().numpy())
            trues.append(b.y.cpu().numpy())
            log_vars.append(lv.cpu().numpy())
    return (np.concatenate(preds),np.concatenate(trues), np.concatenate(log_vars))

def expected_calibration_error(preds, trues, log_vars, temperature=1.0, n_bins=20):
    stds = np.exp(0.5*log_vars)*temperature
    errors = np.abs(preds - trues)
    levels = np.linspace(0.05, 0.95, n_bins)
    calib_errors = []
    for level in levels:
        z = norm.ppf((1 +level)/2)
        expected = level
        observed = float(np.mean(errors <= z*stds))
        calib_errors.append(abs(observed-expected))
    return float(np.mean(calib_errors))


def coverage_at_levels(preds, trues, log_vars, temperature=1.0):
    stds = np.exp(0.5*log_vars)*temperature
    errors = np.abs(preds-trues)
    return {"±1σ (expect 68.3%)": float(np.mean(errors <= 1.00*stds)), "±1.96σ (expect 95.0%)": float(np.mean(errors <= 1.96*stds)), "±2σ (expect 95.4%)": float(np.mean(errors <= 2.00*stds)), "±3σ (expect 99.7%)": float(np.mean(errors <= 3.00*stds))}

def fit_temperature(preds, trues, log_vars):
    def ece(log_t):
        t = np.exp(log_t)
        return expected_calibration_error(preds, trues, log_vars, temperature=t)

    result = minimize_scalar(ece,bounds=(-2, 2),method='bounded')
    T = float(np.exp(result.x))
    return T, result.fun

def fit_isotonic_calibration(preds, trues, log_vars):
    from sklearn.isotonic import IsotonicRegression
  
    stds = np.exp(0.5*log_vars)
    levels = np.linspace(0.01, 0.99, 99)
    pred_cov = []
    true_cov = []
    for level in levels:
        z = norm.ppf((1 + level) / 2)
        pred_cov.append(level)
        true_cov.append(float(np.mean(np.abs(preds-trues) <= z*stds)))

    ir = IsotonicRegression(out_of_bounds='clip')
    ir.fit(pred_cov, true_cov)
    return ir, pred_cov, true_cov

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_path = 'checkpoints/best_model_v2.pt'
    if not os.path.exists(ckpt_path):
        print('Run src/train_v2.py first.'); return

    print('Loading model...')
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
    meta = ckpt['meta']; cfg = ckpt.get('config', {})
    model = STGNNv2(f_local=meta['f_local'], f_climate=meta['f_climate'], hidden_dim=cfg.get('hidden_dim', 128), n_heads=cfg.get('n_heads', 4),t_steps=meta['t_steps'], n_local_feat=len(meta['local_feat_names']), n_climate_feat=len(meta['climate_feat_names']),probabilistic=True)
    model.load_state_dict(ckpt['model_state']); model.to(device)

    train_loader, val_loader, test_loader, _ = make_splits(meta.get('data_dir', 'data/processed'), batch_size=32)

    print('Collecting val predictions for calibration fitting...')
    val_p, val_t, val_lv = collect_predictions(model, val_loader, device)
    print('Collecting test predictions for evaluation...')
    test_p, test_t, test_lv = collect_predictions(model, test_loader, device)

    ece_before = expected_calibration_error(test_p, test_t, test_lv)
    cov_before = coverage_at_levels(test_p, test_t, test_lv)

    print(f'\nBefore calibration')
    print(f' ECE: {ece_before:.4f}  (lower=better, 0=perfect)')
    for label, val in cov_before.items():
        ideal = float(label.split('(expect ')[1].rstrip('%)')) / 100
        ok = 'yy' if abs(val-ideal) < 0.05 else 'xx'
        print(f' {label} actual={val:.3f}  {ok}')

    print(f'\nFitting temperature scaling on val set...')
    T, ece_val = fit_temperature(val_p, val_t, val_lv)
    print(f'  Optimal temperature T = {T:.4f}  (val ECE = {ece_val:.4f})')
    print(f'T > 1 means model was overconfident (std too small); dividing std by T')

    ece_after=expected_calibration_error(test_p, test_t, test_lv, temperature=T)
    cov_after=coverage_at_levels(test_p, test_t, test_lv, temperature=T)

    print(f'\nAfter temperature scaling (T={T:.3f})')
    print(f'ECE: {ece_after:.4f}  (was {ece_before:.4f}, improvement: {ece_before-ece_after:.4f})')
    for label, val in cov_after.items():
        ideal = float(label.split('(expect ')[1].rstrip('%)')) / 100
        ok = 'yy' if abs(val-ideal) < 0.05 else 'xx'
        print(f'{label} actual={val:.3f}  {ok}')

    print(f'\n Calibration summary')
    stds_raw = np.exp(0.5*test_lv)
    stds_cal = stds_raw*T
    errors = np.abs(test_p-test_t)
    print(f'Mean raw std: {stds_raw.mean():.4f}')
    print(f'Mean calibrated std: {stds_cal.mean():.4f}')
    print(f'Mean absolute error: {errors.mean():.4f}')
    ratio_before = stds_raw.mean() / errors.mean()
    ratio_after = stds_cal.mean() / errors.mean()
    print(f'std/MAE ratio before: {ratio_before:.2f}x  (ideal ~1.25)')
    print(f'std/MAE ratio after: {ratio_after:.2f}x  (ideal ~1.25)')
    ece_pct_improve = (ece_before-ece_after) / ece_before*100
    print(f'ECE improvement: {ece_pct_improve:.1f}%')

    calib_ckpt = {ckpt, 'temperature': T, 'ece_before': ece_before,'ece_after': ece_after}
    out_path = 'checkpoints/calibrated_model_v2.pt'
    torch.save(calib_ckpt, out_path)
    print(f'\nSaved calibrated checkpoint -> {out_path}')
    print('mean, log_var = model(batch)')
    print(f'calibrated_std = torch.exp(0.5*log_var)*{T:.4f}')

if __name__ == '__main__':
    main()
