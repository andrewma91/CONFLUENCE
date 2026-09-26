import os
import json
import torch
from torch.utils.data import random_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


class EcosystemDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str):
        self.data_dir = data_dir

        meta_path = os.path.join(data_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json not found in {data_dir}. Run src/generate_data.py.")
        with open(meta_path) as f:
            self.meta = json.load(f)

        self.files = sorted(
            f for f in os.listdir(data_dir)
            if f.startswith("sample_") and f.endswith(".pt")
        )
        if not self.files:
            raise FileNotFoundError(f"No sample_*.pt files found in {data_dir}. Run src/generate_data.py.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Data:
        raw = torch.load(os.path.join(self.data_dir, self.files[idx]),weights_only=False)
        return Data(x = torch.as_tensor(raw["x_local"], dtype=torch.float), edge_index = raw["edge_local"], y = torch.as_tensor(raw["y"], dtype=torch.float), x_climate = torch.as_tensor(raw["x_climate"], dtype=torch.float), edge_clim = raw["edge_clim"])

    @property
    def f_local(self) -> int:
        return self.meta["f_local"]

    @property
    def f_climate(self) -> int:
        return self.meta["f_climate"]


def make_splits(data_dir: str, train_frac: float = 0.70, val_frac: float = 0.15, batch_size: int = 16, seed: int = 42):
    dataset = EcosystemDataset(data_dir)
    n = len(dataset)
    n_train = int(n*train_frac)
    n_val = int(n*val_frac)
    n_test = n-n_train-n_val

    g = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(dataset,[n_train, n_val, n_test],generator=g)

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = loader(train_ds, shuffle=True)
    val_loader = loader(val_ds, shuffle=False)
    test_loader = loader(test_ds, shuffle=False)

    print("Dataset splits:")
    print(f"Train: {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"Val: {len(val_ds)} samples ({len(val_loader)} batches)")
    print(f"Test: {len(test_ds)} samples ({len(test_loader)} batches)")
    print(f"f_local={dataset.f_local} f_climate={dataset.f_climate}")

    return train_loader, val_loader, test_loader, dataset.meta

if __name__ == "__main__":
    train_loader, val_loader, test_loader, meta = make_splits("data/processed")
    batch = next(iter(train_loader))
    print("\nBatch shapes:")
    for attr in ["x", "edge_index", "y", "x_climate", "edge_clim", "batch"]:
        print(f"  batch.{attr}: {getattr(batch, attr).shape}")
    print(f"  num_graphs: {batch.num_graphs}")
