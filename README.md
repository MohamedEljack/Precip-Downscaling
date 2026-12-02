# Precipitation Downscaling with Diffusion Models

Downscales coarse precipitation fields to 10x higher resolution using a conditional diffusion model (DDPM with a UNet). Trained on hourly MRMS precipitation data from NOAA.

## How it works

1. Download hourly MRMS precipitation GRIB2 files from the public AWS bucket `noaa-mrms-pds`.
2. Apply a `log1p` transform and coarsen by 10x (spatial averaging) to make the low-res input.
3. Cut into aligned patches (240x240 high-res, 24x24 low-res, stride 120).
4. Train a UNet to predict the noise added to the high-res patch, conditioned on the low-res patch.
5. Generate high-res fields by denoising from random noise, conditioned on a low-res input.

## Project structure

```
.
├── train.py                 # download data, train, save best checkpoint and a sample figure
├── evaluate.py              # RMSE, MAE, correlation, detection scores, power spectrum, plots
├── diagnose.py              # step-by-step check of sampling and denormalization
├── requirements.txt
└── downscaling/
    ├── config.py            # all settings (dates, patch size, model, training, paths)
    ├── checkpoint.py        # build and load models
    ├── diffusion.py         # DiffusionDownscaler: DDPM / DDIM sampling and train step
    ├── training.py          # training loop and validation
    ├── diagnostics.py       # logic behind diagnose.py
    ├── data/
    │   ├── downloader.py    # MRMSDownloader (S3 download, GRIB2 loading)
    │   ├── preprocessing.py # normalization, coarsening, patch extraction
    │   ├── dataset.py       # PrecipitationDataset
    │   └── pipeline.py      # load data and build the time-split train/val datasets
    ├── models/
    │   ├── blocks.py        # time embedding, residual and attention blocks
    │   └── unet.py          # UNetDiffusion
    └── evaluation/
        ├── metrics.py       # metric computation and aggregation
        ├── plots.py         # evaluation and training figures
        └── evaluator.py     # PrecipitationEvaluator
```

## Setup

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended.

## Usage

Train (downloads data to `mrms_data/` on first run):

```bash
python train.py
```

This saves the best checkpoint to `checkpoints/best_diffusion_downscaler.pth` and a sample figure to `outputs/downscaling_result.png`.

Evaluate a trained checkpoint:

```bash
python evaluate.py                    # defaults: 50 validation patches
python evaluate.py --num-samples 100
```

Run the diagnostic:

```bash
python diagnose.py
```

Generate from a low-res tensor in your own code:

```python
import torch
from downscaling.checkpoint import load_trained_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model, diffusion, _ = load_trained_model("checkpoints/best_diffusion_downscaler.pth", device)

high_res = diffusion.sample(low_res)                 # full 1000-step sampling
high_res = diffusion.ddim_sample(low_res, steps=50)  # much faster
```

Outputs are in log1p space. Convert back to mm/hr with `np.expm1`.

## Configuration

Settings live in `downscaling/config.py`:

- `START_DATE`, `END_DATE`: date range to download
- `COARSEN_FACTOR`: downscaling factor (default 10)
- `PATCH_SIZE`: must be a multiple of `COARSEN_FACTOR` and of 8 (default 240)
- `BATCH_SIZE`, `NUM_EPOCHS`, `LEARNING_RATE`
- `MODEL_KWARGS`: UNet width, depth and number of residual blocks

## Notes

- Train/validation is split by time so overlapping patches never appear in both sets.
- `train.py`, `evaluate.py` and `diagnose.py` all build their data through `downscaling.data.build_datasets`, so they use the same patch size, stride and time split.
- `--max-files` on `evaluate.py` and `diagnose.py` loads only the first N local files. This is faster but changes the time split, so use it for quick checks only.
- If no MRMS data is found or cfgrib is not installed, the scripts stop with an error message.
- Checkpoints trained with the earlier single-file version load as is. If you have an old `best_diffusion_downscaler.pth`, move it to `checkpoints/`.
