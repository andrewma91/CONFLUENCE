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

# Potomac watershed USGS gauge IDs (ordered upstream -> downstream)
USGS_GAUGE_IDS = ["01594440", "01599000", "01610000", "01614500", "01636500", "01634000", "01643000", "01645000", "01646500", "01648000", "01649500", "01656000"]

# ERA5 grid cells covering the Potomac watershed (~37-40N, 76-80W)
ERA5_LAT_LON = [(39.5, -79.0), (39.5, -78.0), (39.5, -77.0), (38.5, -79.0), (38.5, -78.0), (38.5, -77.0)]


def _make_watershed_edges(n):
    edges = [[i, i+1] for i in range(n-1)]
    edges += [[i, i+2] for i in range(0, n-3, 3)]
    return torch.tensor(edges, dtype=torch.long).T

def _make_climate_edges(n):
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            if j - i <= 2:
                edges += [[i,j],[j,i]]
    return torch.tensor(edges, dtype=torch.long).T

EDGE_LOCAL = _make_watershed_edges(N_LOCAL)
EDGE_CLIM = _make_climate_edges(N_CLIMATE)
