import os
import sys
import json
import numpy as np
import torch

np.random.seed(42)

N_LOCAL = 12 
N_CLIMATE = 6 
T_STEPS = 8 
N_SAMPLES = 1000
NOISE_STD = 0.03

LOCAL_FEAT_NAMES = ["streamflow", "soil_moisture", "ndvi", "precip_local", "temp_local"]
CLIMATE_FEAT_NAMES = ["temp", "humidity", "pressure", "wind_speed"]
F_LOCAL = len(LOCAL_FEAT_NAMES)
F_CLIMATE = len(CLIMATE_FEAT_NAMES)


def _make_watershed_edges(n: int) -> torch.Tensor:
    edges = [[i, i + 1] for i in range(n - 1)]
    edges += [[i, i + 2] for i in range(0, n - 3, 3)] 
    return torch.tensor(edges, dtype=torch.long).T


def _make_climate_edges(n: int) -> torch.Tensor:
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if j - i <= 2:
                edges += [[i, j], [j, i]]
    return torch.tensor(edges, dtype=torch.long).T


EDGE_LOCAL = _make_watershed_edges(N_LOCAL)
EDGE_CLIM = _make_climate_edges(N_CLIMATE)

def _season(week: float) -> float:
    return 0.5 + 0.5 * np.sin(2.0 * np.pi * week / 52.0)

def generate_raw_sample(sample_idx: int):
    t0 = sample_idx % 52 
    enso = 0.4 * np.sin(2.0 * np.pi * sample_idx / 60.0)

    x_local = np.zeros((N_LOCAL, F_LOCAL, T_STEPS), dtype=np.float32)
    for t in range(T_STEPS):
        s = _season(t0 + t)
        for n in range(N_LOCAL):
            up = (N_LOCAL - n) / N_LOCAL

            sf = (s * 50 + np.random.randn() * 5)*up
            x_local[n, 0, t] = max(0.0, sf)
            sm = 0.15 + s * 0.45 + np.random.randn() * 0.04
            x_local[n, 1, t] = float(np.clip(sm, 0.0, 1.0))
            nd = 0.20 + s * 0.60 + np.random.randn() * 0.04
            x_local[n, 2, t] = float(np.clip(nd, 0.0, 1.0))
            pr = s * 90.0 + np.random.randn() * 10.0
            x_local[n, 3, t] = max(0.0, pr)
            tp = 4.0 + s * 22.0 + np.random.randn() * 1.5
            x_local[n, 4, t] = float(np.clip(tp, -10.0, 45.0))

    x_climate = np.zeros((N_CLIMATE, F_CLIMATE, T_STEPS), dtype=np.float32)
    for t in range(T_STEPS):
        s = _season(t0 + t)
        for c in range(N_CLIMATE):
            tp = 6.0 + s * 20.0 + enso * 2.5 + np.random.randn() * 0.8
            x_climate[c, 0, t] = float(np.clip(tp, -20.0, 50.0))

            hu = 0.45 + s * 0.28 + np.random.randn() * 0.015
            x_climate[c, 1, t] = float(np.clip(hu, 0.05, 0.98))
            ps = 1013.0 + np.random.randn() * 3.0
            x_climate[c, 2, t] = float(np.clip(ps, 950.0, 1060.0))
            ws = 2.5 + np.random.randn() * 0.8
            x_climate[c, 3, t] = max(0.0, ws)

    future_s = _season(t0 + T_STEPS + 4)
    base_ndvi = 0.20 + future_s * 0.60
    mean_soilm = x_local[:, 1, :].mean(axis=1)

    y = np.zeros(N_LOCAL, dtype=np.float32)
    for n in range(N_LOCAL):
        upstream_w = 0.5 + 0.5 * (N_LOCAL - n) / N_LOCAL
        local_eff = 0.25 * (mean_soilm[n] - 0.375)
        climate_eff = upstream_w * 0.08 * enso
        y[n] = base_ndvi + local_eff + climate_eff
        y[n] += float(np.random.randn() * NOISE_STD)
        y[n] = float(np.clip(y[n], 0.0, 1.0))

    return x_local, x_climate, y

def _compute_global_stats(n_samples: int) -> dict:
    print("  Computing normalisation statistics (pass 1)...")
    all_local, all_clim = [], []
    for i in range(n_samples):
        xl, xc, _ = generate_raw_sample(i)
        all_local.append(xl.transpose(0, 2, 1).reshape(-1, F_LOCAL))
        all_clim.append( xc.transpose(0, 2, 1).reshape(-1, F_CLIMATE))
    al = np.concatenate(all_local, axis=0)
    ac = np.concatenate(all_clim, axis=0)
    return {"local_mean": al.mean(0).tolist(), "local_std": al.std(0).tolist(), "clim_mean": ac.mean(0).tolist(), "clim_std": ac.std(0).tolist()}

def _normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / (std + 1e-8)

def build_dataset(out_dir: str, n_samples: int = N_SAMPLES) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    print(f"Generating {n_samples} samples -> {out_dir}")

    stats = _compute_global_stats(n_samples)
    local_mean = np.array(stats["local_mean"], dtype=np.float32)
    local_std = np.array(stats["local_std"], dtype=np.float32)
    clim_mean = np.array(stats["clim_mean"], dtype=np.float32)
    clim_std = np.array(stats["clim_std"], dtype=np.float32)

    print("  Writing samples (pass 2)...")
    for i in range(n_samples):
        xl, xc, y = generate_raw_sample(i)

        xl_n = _normalize(xl, local_mean[None, :, None], local_std[None, :, None])
        xc_n = _normalize(xc, clim_mean[None, :, None], clim_std[None, :, None])

        sample = {"x_local": xl_n.reshape(N_LOCAL, -1).astype(np.float32), "x_climate": xc_n.reshape(N_CLIMATE, -1).astype(np.float32), "edge_local": EDGE_LOCAL, "edge_clim": EDGE_CLIM, "y": y}
        torch.save(sample, os.path.join(out_dir, f"sample_{i:04d}.pt"))

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n_samples}")

    meta = {"n_local": N_LOCAL, "n_climate": N_CLIMATE, "f_local": F_LOCAL * T_STEPS, "f_climate": F_CLIMATE * T_STEPS, "t_steps": T_STEPS, "n_samples": n_samples, "local_feat_names": LOCAL_FEAT_NAMES, "climate_feat_names": CLIMATE_FEAT_NAMES, "normalization": stats}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Done.")
    return meta

def verify_physical_ranges(out_dir: str, n_check: int = 100) -> bool:
    print(f"\nChecking physical ranges ({n_check} samples)...")
    issues = []
    for i in range(n_check):
        xl, xc, y = generate_raw_sample(i)
        checks = [(xl[:, 0, :].min() >= 0, "streamflow < 0"), (xl[:, 1, :].min() >= 0, "soil_moisture < 0"), (xl[:, 1, :].max() <= 1, "soil_moisture > 1"), (xl[:, 2, :].min() >= 0, "ndvi < 0"), (xl[:, 2, :].max() <= 1, "ndvi > 1"), (xl[:, 3, :].min() >= 0, "local_precip < 0"), (xc[:, 1, :].min() >= 0, "humidity < 0"), (xc[:, 1, :].max() <= 1, "humidity > 1"), (xc[:, 3, :].min() >= 0, "wind_speed < 0"), (y.min() >= 0, "label NDVI < 0"), (y.max() <= 1, "label NDVI > 1")]
        for ok, msg in checks:
            if not ok:
                issues.append(f"sample {i}: {msg}")
    if issues:
        for iss in issues[:5]:
            print(f"FAIL: {iss}")
        return False
    print("All passed")
    return True

def verify_signal(out_dir: str, n_check: int = 300) -> None:
    try:
        from scipy.stats import pearsonr
    except ImportError:
        print("scipy not installed")
        return

    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".pt"))[:n_check]
    samples = [torch.load(os.path.join(out_dir, f), weights_only=False) for f in files]

    labels = np.array([s["y"] for s in samples])
    soilm_t0 = np.array([s["x_local"][:, 1] for s in samples])
    clim_temp = np.array([s["x_climate"][:, 0].mean() for s in samples])

    r_soil, _ = pearsonr(soilm_t0.mean(1), labels.mean(1))
    r_clim, _ = pearsonr(clim_temp, labels.mean(1))

    print(f"\nSignal verification ({len(samples)} samples):")
    print(f"NDVI label mean={labels.mean():.3f} std={labels.std():.3f}")
    print(f"Corr(soil_moisture -> future NDVI): {r_soil:+.3f} (want > 0.4)")
    print(f"Corr(climate_temp -> future NDVI): {r_clim:+.3f} (want > 0.2)")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_SAMPLES
    meta = build_dataset("data/processed", n_samples=n)

    print("\nSample shapes (sample_0000):")
    s = torch.load("data/processed/sample_0000.pt", weights_only=False)
    for k, v in s.items():
        print(f"  {k}: {tuple(v.shape)}")

    verify_physical_ranges("data/processed")
    verify_signal("data/processed")
