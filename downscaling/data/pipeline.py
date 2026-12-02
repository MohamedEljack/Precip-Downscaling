import os

import numpy as np

from .. import config
from .dataset import PrecipitationDataset
from .preprocessing import PrecipDataPreprocessor

PRECIP_VAR_CANDIDATES = ("unknown", "tp", "pcp", "precip", "precipitation")


def list_local_files(data_dir=config.DATA_DIR, max_files=None):
    if not os.path.isdir(data_dir):
        return []
    files = sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".grib2.gz") or f.endswith(".grib2")
    )
    return files[:max_files] if max_files else files


def extract_precip_array(ds):
    var_names = list(ds.data_vars)

    precip_var = next((v for v in PRECIP_VAR_CANDIDATES if v in ds.data_vars), None)
    if precip_var is None and var_names:
        precip_var = var_names[0]
    if precip_var is None:
        return None

    data = ds[precip_var].values
    if data.ndim == 4:
        data = data[:, 0, :, :]
    elif data.ndim == 2:
        data = data[np.newaxis, :, :]

    data = np.maximum(np.nan_to_num(data, nan=0.0), 0)

    limit = config.MAX_GRID_SIZE
    if data.shape[1] > limit or data.shape[2] > limit:
        data = data[:, :limit, :limit]

    return data


def load_precip_array(files, downloader):
    if not files:
        raise SystemExit("No MRMS data found. Run train.py first or place GRIB2 files in the data directory.")
    ds = downloader.load_grib_files(files)
    if ds is None:
        raise SystemExit("None of the MRMS files could be read.")
    data = extract_precip_array(ds)
    if data is None:
        raise SystemExit("No precipitation variable found in the MRMS data.")
    return data


def build_datasets(high_res_data,
                   coarsen_factor=config.COARSEN_FACTOR,
                   patch_size=config.PATCH_SIZE,
                   stride=config.PATCH_STRIDE,
                   train_fraction=config.TRAIN_FRACTION):
    preprocessor = PrecipDataPreprocessor(coarsen_factor=coarsen_factor)

    high_res_norm = preprocessor.normalize_precip(high_res_data, method="log")
    low_res_norm = preprocessor.coarsen_spatial(high_res_norm, coarsen_factor)

    high_patches, low_patches, time_idx = preprocessor.create_patches(
        high_res_norm, low_res_norm,
        patch_size=patch_size, stride=stride, return_time_idx=True,
    )
    if len(high_patches) == 0:
        raise SystemExit("No patches with precipitation were found in the data.")

    cutoff_t = int(train_fraction * (time_idx.max() + 1))
    train_mask = time_idx < cutoff_t
    val_mask = ~train_mask

    train_dataset = PrecipitationDataset(high_patches[train_mask], low_patches[train_mask])
    val_dataset = PrecipitationDataset(high_patches[val_mask], low_patches[val_mask])
    return train_dataset, val_dataset
