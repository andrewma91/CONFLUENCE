import os
import sys
import json
import time
import argparse
import warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")

N_LOCAL = 12
N_CLIMATE = 6
T_STEPS = 8
N_SAMPLES = 700 
NOISE_STD = 0.01

LOCAL_FEAT_NAMES = ["streamflow", "soil_moisture", "ndvi", "precip_local", "temp_local"]
CLIMATE_FEAT_NAMES = ["temp", "humidity", "pressure", "wind_speed"]
F_LOCAL = len(LOCAL_FEAT_NAMES)
F_CLIMATE = len(CLIMATE_FEAT_NAMES)

USGS_GAUGE_IDS = ["01594440", "01599000", "01610000", "01614500", "01636500", "01634000", "01643000", "01645000", "01646500", "01648000", "01649500", "01656000"]
ERA5_LAT_LON = [(39.5, -79.0), (39.5, -78.0), (39.5, -77.0), (38.5, -79.0), (38.5, -78.0), (38.5, -77.0)]

def _make_watershed_edges(n):
    edges = [[i, i+1] for i in range(n-1)]
    edges += [[i, i+2] for i in range(0, n-3, 3)]
    return torch.tensor(edges, dtype=torch.long).T

def _make_climate_edges(n):
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            if j-i<=2:
                edges += [[i,j],[j,i]]
    return torch.tensor(edges, dtype=torch.long).T

EDGE_LOCAL = _make_watershed_edges(N_LOCAL)
EDGE_CLIM = _make_climate_edges(N_CLIMATE)


def fetch_usgs_streamflow(gauge_ids, start_date="2010-01-01", end_date="2023-12-31"):
    try:
        import requests
        import pandas as pd
    except ImportError:
        print("requests/pandas not installed. Run: pip install requests pandas")
        return None

    print(f" Fetching USGS streamflow for {len(gauge_ids)} gauges...")
    all_series = {}

    for gid in gauge_ids:
        url = (f"https://waterservices.usgs.gov/nwis/dv/" f"?format=json&sites={gid}&startDT={start_date}&endDT={end_date}" f"&statCd=00003&parameterCd=00060")
        try:
            resp = requests.get(url, timeout=30)
            data = resp.json()
            ts = data["value"]["timeSeries"]
            if not ts:
                print(f"{gid}: no data")
                all_series[gid] = pd.Series(dtype=float)
                continue
            vals = ts[0]["values"][0]["value"]
            dates = pd.to_datetime([v["dateTime"][:10] for v in vals])
            values = np.array(pd.to_numeric([v["value"] for v in vals], errors="coerce"), dtype=float)
            s = pd.Series(values, index=dates)
            s[s < 0] = np.nan
            all_series[gid] = s
            print(f"{gid}: {len(s)} daily records")
            time.sleep(0.3)
        except Exception as e:
            print(f"{gid}: fetch failed ({e})")
            all_series[gid] = pd.Series(dtype=float)

    non_empty = {k: v for k, v in all_series.items() if len(v) > 0}
    if not non_empty:
        print("USGS: no data returned for any gauge, falling back to synthetic")
        return None
    df = pd.DataFrame(non_empty)
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.resample("W").mean()
    print(f"USGS: {len(df)} weekly records, {df.shape[1]} gauges")
    return df


def fetch_usgs_synthetic_fallback(n_weeks=700):
    import pandas as pd
    print("Using synthetic USGS fallback")
    dates = pd.date_range("2010-01-01", periods=n_weeks, freq="W")
    week = np.arange(n_weeks)
    data = {}
    for i, gid in enumerate(USGS_GAUGE_IDS):
        upstream_scale = (N_LOCAL - i) / N_LOCAL
        seasonal = 200 * upstream_scale*(0.5 + 0.5 * np.sin(2*np.pi*week/52-np.pi/4))
        noise = np.random.randn(n_weeks)*20*upstream_scale
        data[gid] = np.maximum(0, seasonal+noise)
    return pd.DataFrame(data, index=dates)

def fetch_modis_ndvi_real(ndvi_csv_path):
    import pandas as pd
    df = pd.read_csv(ndvi_csv_path, index_col='date', parse_dates=True)
    df = df.sort_index()
    gauge_ids = ["01594440","01599000","01610000","01614500", "01636500","01634000","01643000","01645000", "01646500","01648000","01649500","01656000"]
    df.columns = gauge_ids
    df_weekly = df.resample('W').mean()
    df_weekly = df_weekly.interpolate(method='time', limit=3)
    df_weekly = df_weekly.clip(lower=0.0, upper=1.0)
    print(f"MODIS NDVI (real): {len(df_weekly)} weekly records")
    print(f"Date range: {df_weekly.index[0].date()} to {df_weekly.index[-1].date()}")
    print(f"NDVI mean={df_weekly.mean().mean():.3f} std={df_weekly.std().mean():.3f}")
    return df_weekly


def fetch_modis_ndvi_synthetic(n_weeks=700):
    import pandas as pd
    print("Using synthetic MODIS NDVI")
    dates = pd.date_range("2010-01-01", periods=n_weeks, freq="W")
    week = np.arange(n_weeks)
    data = {}
    for i, gid in enumerate(USGS_GAUGE_IDS):
        ndvi = 0.50+0.30*np.sin(2*np.pi*week/52-np.pi/3)
        ndvi += np.random.randn(n_weeks)*0.03
        ndvi = np.clip(ndvi, 0.0, 1.0)
        data[gid] = ndvi
    return pd.DataFrame(data, index=dates)

def fetch_era5_synthetic(n_weeks=700):
    import pandas as pd
    print("Using synthetic ERA5 fallback")
    week = np.arange(n_weeks)
    all_cells = {}
    for ci, (lat, lon) in enumerate(ERA5_LAT_LON):
        s = 0.5+0.5*np.sin(2*np.pi*week/52-np.pi/3)
        enso = 0.4*np.sin(2*np.pi*week/260)
        cell = {"temp": 5 + s*22 + enso*2 + np.random.randn(n_weeks)*0.8, "humidity": np.clip(0.45 + s*0.35 + np.random.randn(n_weeks)*0.03, 0, 1), "pressure": np.clip(1013 + np.random.randn(n_weeks)*3, 950, 1060), "wind_speed":np.maximum(0, 2.5 + np.random.randn(n_weeks)*0.8)}
        dates = pd.date_range("2010-01-01", periods=n_weeks, freq="W")
        all_cells[ci] = pd.DataFrame(cell, index=dates)
    return all_cells


def fetch_era5_real(start="2010-01-01", end="2023-12-31"):
    try:
        import cdsapi, xarray as xr
    except ImportError:
        print("cdsapi/xarray not installed. Run: pip install cdsapi xarray netCDF4")
        return None

    print("Fetching ERA5 from CDS API")
    c = cdsapi.Client()
    lats = [str(lat) for lat, _ in ERA5_LAT_LON]
    lons = [str(lon) for _, lon in ERA5_LAT_LON]
    bbox = [max(float(l) for l in lats)+1, min(float(l) for l in lons)-1, min(float(l) for l in lats)-1, max(float(l) for l in lons)+1]

    os.makedirs("data/era5_yearly", exist_ok=True)
    start_year = int(start[:4])
    end_year = int(end[:4])

    yearly_paths = []
    for year in range(start_year,end_year+1):
        out_path = f"data/era5_yearly/era5_{year}.nc"
        yearly_paths.append(out_path)
        if os.path.exists(out_path):
            print(f"{year}: already downloaded, skipping")
            continue
        print(f"{year}: requesting from CDS")
        try:
            c.retrieve("reanalysis-era5-single-levels", {"product_type": "reanalysis", "variable": ["2m_temperature", "total_precipitation", "2m_dewpoint_temperature",
                                                        "surface_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind",
                                                        "surface_solar_radiation_downwards"], "year": [str(year)],
                                                        "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}"
                                                        for d in range(1, 32)], "time": "12:00", "area": bbox, "format": "netcdf"}, out_path)
            print(f"{year}: saved -> {out_path}")
        except Exception as e:
            print(f"{year}: FAILED ({e})")
            print(f"Continuing with years already downloaded")
            break

    yearly_paths = [p for p in yearly_paths if os.path.exists(p)]
    if not yearly_paths:
        print("No ERA5 years downloaded successfully.")
        return None

    print(f"Combining {len(yearly_paths)} yearly files")

    import zipfile
    real_nc_paths = []
    for p in yearly_paths:
        if zipfile.is_zipfile(p):
            extract_dir = p.replace(".nc", "_extracted")
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(p) as zf:
                names = zf.namelist()
                nc_name = next((n for n in names if n.endswith(".nc")), names[0])
                zf.extract(nc_name, extract_dir)
            real_nc_paths.append(os.path.join(extract_dir, nc_name))
            print(f"{os.path.basename(p)}: unzipped -> {nc_name}")
        else:
            real_nc_paths.append(p)

    datasets = [xr.open_dataset(p, engine="netcdf4") for p in real_nc_paths]
    ds = xr.concat(datasets, dim="time")

    import pandas as pd
    all_cells = {}
    for ci, (lat, lon) in enumerate(ERA5_LAT_LON):
        cell_ds = ds.sel(latitude=lat, longitude=lon, method="nearest")
        cs = cell_ds.squeeze(drop=True)
        times = pd.to_datetime(cs["valid_time"].values)
        sort_idx = np.argsort(times)
        t2m = cs["t2m"].values.ravel()[sort_idx]
        d2m = cs["d2m"].values.ravel()[sort_idx]
        sp = cs["sp"].values.ravel()[sort_idx]
        u10 = cs["u10"].values.ravel()[sort_idx]
        v10 = cs["v10"].values.ravel()[sort_idx]
        times = times[sort_idx]

        df = pd.DataFrame({"temp": t2m - 273.15, "humidity": np.clip(d2m / t2m, 0.0, 1.0), "pressure": sp / 100.0, "wind_speed": np.sqrt(u10**2 + v10**2)}, index=times)
        all_cells[ci] = df.resample("W").mean()
    return all_cells

def build_samples_from_real(streamflow_df, ndvi_df, era5_cells, out_dir, n_samples=N_SAMPLES, future_weeks=4):
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)

    common_idx = streamflow_df.index
    for ci in era5_cells:
        common_idx = common_idx.intersection(era5_cells[ci].index)
    common_idx = common_idx.intersection(ndvi_df.index)
    common_idx = common_idx.sort_values()

    min_len = T_STEPS + future_weeks + 1
    if len(common_idx) < min_len:
        raise ValueError(f"Not enough overlapping data: {len(common_idx)} weeks, need {min_len}")

    print(f"Common weekly records: {len(common_idx)}")
    print(f"Building {n_samples} sliding-window samples")

    sf_vals = streamflow_df.reindex(common_idx).values
    sf_mean, sf_std = np.nanmean(sf_vals), np.nanstd(sf_vals)
    nd_vals = ndvi_df.reindex(common_idx).values
    nd_mean, nd_std = np.nanmean(nd_vals), np.nanstd(nd_vals)

    clim_vals = np.stack([era5_cells[ci].reindex(common_idx).values for ci in range(N_CLIMATE)], axis=1)
    clim_mean = np.nanmean(clim_vals.reshape(-1, F_CLIMATE), axis=0)
    clim_std = np.nanstd( clim_vals.reshape(-1, F_CLIMATE), axis=0)

    sm_proxy = streamflow_df.reindex(common_idx).rolling(2, min_periods=1).mean()
    local_temp = era5_cells[0].reindex(common_idx)["temp"].values
    max_start = len(common_idx) - T_STEPS - future_weeks - 1
    n_samples = min(n_samples, max_start)
    starts = np.linspace(0, max_start, n_samples, dtype=int)

    written = 0
    for si, t0 in enumerate(starts):
        t_end = t0 + T_STEPS
        t_label = t_end + future_weeks

        xl = np.zeros((N_LOCAL, F_LOCAL, T_STEPS), dtype=np.float32)
        for n in range(N_LOCAL):
            gid = USGS_GAUGE_IDS[n]
            sf = streamflow_df[gid].reindex(common_idx).values[t0:t_end]
            nd = ndvi_df[gid].reindex(common_idx).values[t0:t_end]
            sm = sm_proxy[gid].values[t0:t_end]
            hu = era5_cells[0].reindex(common_idx)["humidity"].values[t0:t_end]
            tp = local_temp[t0:t_end]

            xl[n, 0, :] = np.nan_to_num((sf-sf_mean)/(sf_std+1e-8))
            xl[n, 1, :] = np.nan_to_num((sm-sf_mean)/(sf_std+1e-8))
            xl[n, 2, :] = np.nan_to_num((nd-nd_mean)/(nd_std+1e-8))
            xl[n, 3, :] = np.nan_to_num((hu-clim_mean[1])/(clim_std[1]+1e-8))
            xl[n, 4, :] = np.nan_to_num((tp-clim_mean[0])/(clim_std[0]+1e-8))

        xc = np.zeros((N_CLIMATE, F_CLIMATE, T_STEPS), dtype=np.float32)
        for c in range(N_CLIMATE):
            cvals = era5_cells[c].reindex(common_idx).values[t0:t_end]
            normed = (cvals-clim_mean)/(clim_std+1e-8)
            xc[c, :, :] = np.nan_to_num(normed.T)

        y = np.zeros(N_LOCAL, dtype=np.float32)
        for n in range(N_LOCAL):
            gid = USGS_GAUGE_IDS[n]
            val = ndvi_df[gid].reindex(common_idx).values[t_label]
            y[n] = float(np.nan_to_num(np.clip(val, 0.0, 1.0)))

        sample = {"x_local": xl.reshape(N_LOCAL, -1).astype(np.float32),"x_climate": xc.reshape(N_CLIMATE, -1).astype(np.float32), "edge_local":EDGE_LOCAL, "edge_clim": EDGE_CLIM, "y": y}
        torch.save(sample, os.path.join(out_dir, f"sample_{si:04d}.pt"))
        written += 1

        if (si + 1)%100 == 0:
            print(f"{si+1}/{n_samples}")

    meta = {"n_local": N_LOCAL, "n_climate": N_CLIMATE, "f_local": F_LOCAL * T_STEPS, "f_climate": F_CLIMATE * T_STEPS, "t_steps": T_STEPS, "n_samples": written, "local_feat_names": LOCAL_FEAT_NAMES, "climate_feat_names": CLIMATE_FEAT_NAMES, "normalization": {}, "source": "real", "gauge_ids": USGS_GAUGE_IDS, "era5_cells": ERA5_LAT_LON}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Wrote {written} samples to {out_dir}")
    return meta

def main():
    parser = argparse.ArgumentParser(description="Fetch real data for ST-GNN")
    parser.add_argument("--mode", default="usgs_only", choices=["usgs_only", "full", "synthetic"], help="usgs_only=USGS+synthetic climate, full=USGS+real ERA5, synthetic=all synthetic")
    parser.add_argument("--out_dir", default="data/processed_real")
    parser.add_argument("--n_samples", type=int, default=N_SAMPLES)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2023-12-31")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Mode: {args.mode} -> {args.out_dir}\n")

    if args.mode == "synthetic":
        sf_df = fetch_usgs_synthetic_fallback()
    else:
        sf_df = fetch_usgs_streamflow(USGS_GAUGE_IDS, args.start, args.end)
        if sf_df is None or sf_df.empty:
            print("USGS fetch failed, using synthetic fallback")
            sf_df = fetch_usgs_synthetic_fallback()

    ndvi_csv = os.path.join("data", "modis", "ndvi_gauge_timeseries.csv")
    if os.path.exists(ndvi_csv):
        ndvi_df = fetch_modis_ndvi_real(ndvi_csv)
    else:
        print("[NOTE] Put ndvi_gauge_timeseries.csv in data/modis/ for real NDVI")
        ndvi_df = fetch_modis_ndvi_synthetic(n_weeks=len(sf_df))
        ndvi_df.index = sf_df.index

    if args.mode == "full":
        era5 = fetch_era5_real(args.start, args.end)
        if era5 is None:
            print("ERA5 fetch failed, using synthetic fallback")
            era5 = fetch_era5_synthetic(n_weeks=len(sf_df))
    else:
        era5 = fetch_era5_synthetic(n_weeks=len(sf_df))

    print(f"\nBuilding {args.n_samples} samples...")
    meta = build_samples_from_real(sf_df, ndvi_df, era5,args.out_dir, args.n_samples)

    print(f"\nDone. {meta['n_samples']} samples in {args.out_dir}/")
    print("To train on this data: python src/train.py  # edit CONFIG['data_dir'] = '{args.out_dir}"")

if __name__ == "__main__":
    main()
