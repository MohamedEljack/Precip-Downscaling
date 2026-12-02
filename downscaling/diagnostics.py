import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .checkpoint import load_trained_model
from .data import (
    MRMSDownloader,
    PrecipDataPreprocessor,
    build_datasets,
    list_local_files,
    load_precip_array,
)

CHECK_TIMESTEPS = (999, 750, 500, 250, 100, 50, 10, 0)


def _section(title):
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)


def _describe(name, values):
    print(f"\n{name}:")
    print(f"  Shape: {tuple(values.shape)}")
    print(f"  Min:   {values.min().item():.6f}")
    print(f"  Max:   {values.max().item():.6f}")
    print(f"  Mean:  {values.mean().item():.6f}")
    print(f"  Std:   {values.std().item():.6f}")


def _has_bad_values(tensor):
    return torch.isnan(tensor).any() or torch.isinf(tensor).any()


def load_validation_dataset(max_files=None):
    files = list_local_files(config.DATA_DIR, max_files=max_files)
    data = load_precip_array(files, MRMSDownloader(output_dir=config.DATA_DIR))
    _, val_dataset = build_datasets(data)
    return val_dataset


def pick_rainy_sample(dataset, search_limit=10, min_max=0.5):
    for i in range(min(search_limit, len(dataset))):
        _, high_res = dataset[i]
        if high_res.max() > min_max:
            return i
    return 0


def trace_sampling(model, diffusion, low_res_batch, device):
    model.eval()
    B = low_res_batch.shape[0]
    x_t = diffusion._init_noise(low_res_batch)

    _describe("Initial noise", x_t)

    with torch.no_grad():
        for t in reversed(range(diffusion.num_timesteps)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)

            if t in CHECK_TIMESTEPS:
                pred = model(x_t, t_batch, low_res_batch)
                print(f"\n  Timestep {t:4d}:")
                print(f"    x_t:  min={x_t.min().item():10.3f}, max={x_t.max().item():10.3f}, "
                      f"mean={x_t.mean().item():8.3f}")
                print(f"    pred: min={pred.min().item():10.3f}, max={pred.max().item():10.3f}, "
                      f"mean={pred.mean().item():8.3f}")
                if _has_bad_values(x_t):
                    print("    WARNING: NaN or Inf detected in x_t")
                if _has_bad_values(pred):
                    print("    WARNING: NaN or Inf detected in predicted noise")
                if x_t.abs().max() > 100:
                    print(f"    WARNING: very large values in x_t (>{x_t.abs().max():.1f})")

            x_t = diffusion.p_sample(x_t, t_batch, low_res_batch)

    return x_t


def check_denormalization(gen_np, true_np):
    print("\nBefore denormalization:")
    print(f"  Generated: min={gen_np.min():.3f}, max={gen_np.max():.3f}")
    print(f"  True:      min={true_np.min():.3f}, max={true_np.max():.3f}")

    gen_clipped = np.clip(gen_np, -10, 10)
    if not np.array_equal(gen_np, gen_clipped):
        print(f"Values were clipped! Original range: [{gen_np.min():.2f}, {gen_np.max():.2f}]")

    gen_denorm = np.expm1(gen_clipped)
    true_denorm = np.expm1(true_np)

    print("\nAfter denormalization (expm1):")
    print(f"  Generated: min={gen_denorm.min():.3f}, max={gen_denorm.max():.3f}, mean={gen_denorm.mean():.3f}")
    print(f"  True:      min={true_denorm.min():.3f}, max={true_denorm.max():.3f}, mean={true_denorm.mean():.3f}")
    if gen_denorm.max() > 1000:
        print("Generated precipitation > 1000 mm/hr")

    return gen_denorm, true_denorm


def save_diagnostic_figure(preprocessor, low_res, gen_np, true_np, gen_denorm, true_denorm,
                           save_path):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    low_np = low_res[0].cpu().numpy()
    vmax = min(max(true_denorm.max(), gen_denorm.max()), 100)


    im = axes[0, 0].imshow(low_np, cmap="viridis")
    axes[0, 0].set_title("Low-Res (Normalized)")
    plt.colorbar(im, ax=axes[0, 0])

    im = axes[0, 1].imshow(true_np, cmap="viridis")
    axes[0, 1].set_title("True High-Res (Normalized)")
    plt.colorbar(im, ax=axes[0, 1])

    im = axes[0, 2].imshow(gen_np, cmap="viridis", vmin=true_np.min(), vmax=true_np.max())
    axes[0, 2].set_title("Generated (Normalized)")
    plt.colorbar(im, ax=axes[0, 2])

    h, w = min(gen_np.shape[0], true_np.shape[0]), min(gen_np.shape[1], true_np.shape[1])
    im = axes[0, 3].imshow(gen_np[:h, :w] - true_np[:h, :w], cmap="RdBu_r", vmin=-2, vmax=2)
    axes[0, 3].set_title("Error (Normalized)")
    plt.colorbar(im, ax=axes[0, 3])


    im = axes[1, 0].imshow(preprocessor.denormalize_precip(low_np, "log"),
                           cmap="Blues", vmin=0, vmax=vmax)
    axes[1, 0].set_title("Low-Res (mm/hr)")
    plt.colorbar(im, ax=axes[1, 0])

    im = axes[1, 1].imshow(true_denorm, cmap="Blues", vmin=0, vmax=vmax)
    axes[1, 1].set_title("True High-Res (mm/hr)")
    plt.colorbar(im, ax=axes[1, 1])

    im = axes[1, 2].imshow(np.clip(gen_denorm, 0, vmax), cmap="Blues", vmin=0, vmax=vmax)
    axes[1, 2].set_title(f"Generated (mm/hr, clipped to {vmax:.0f})")
    plt.colorbar(im, ax=axes[1, 2])

    hist_range = (0, min(100, true_denorm.max()))
    axes[1, 3].hist(true_denorm[true_denorm > 0.1].flatten(), bins=50, alpha=0.5,
                    label="True", density=True, range=hist_range)
    axes[1, 3].hist(gen_denorm[gen_denorm > 0.1].flatten(), bins=50, alpha=0.5,
                    label="Generated", density=True, range=(0, min(100, gen_denorm.max())))
    axes[1, 3].set_xlabel("Precipitation (mm/hr)")
    axes[1, 3].set_ylabel("Density")
    axes[1, 3].set_title("Intensity Distribution (Rain pixels)")
    axes[1, 3].legend()
    axes[1, 3].set_xlim(0, 50)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def report_final_layer(model):
    final_conv = model.final[2]
    weights = final_conv.weight.data
    print("\nFinal output layer weights:")
    print(f"  Shape: {tuple(weights.shape)}")
    print(f"  Min:   {weights.min().item():.6f}")
    print(f"  Max:   {weights.max().item():.6f}")
    print(f"  Mean:  {weights.mean().item():.6f}")
    print(f"  Std:   {weights.std().item():.6f}")

    if final_conv.bias is not None:
        bias = final_conv.bias.data
        print("\nFinal output layer bias:")
        print(f"  Min:   {bias.min().item():.6f}")
        print(f"  Max:   {bias.max().item():.6f}")
        print(f"  Mean:  {bias.mean().item():.6f}")


def run_diagnostics(checkpoint_path=config.CHECKPOINT_PATH, max_files=None,
                    output_path=os.path.join(config.OUTPUT_DIR, "diagnostic_visualization.png")):
    print("=" * 70)
    print("MODEL OUTPUT DIAGNOSTIC")
    print("=" * 70)

    device = config.get_device()

    model, diffusion, _ = load_trained_model(checkpoint_path, device)
    preprocessor = PrecipDataPreprocessor(coarsen_factor=config.COARSEN_FACTOR)

    val_dataset = load_validation_dataset(max_files=max_files)

    sample_idx = pick_rainy_sample(val_dataset)
    low_res, true_high_res = val_dataset[sample_idx]

    _section("DIAGNOSTIC 1: Normalized space (log-transformed)")
    _describe("True high-res (normalized)", true_high_res)
    _describe("Low-res (normalized)", low_res)

    _section("DIAGNOSTIC 2: Diffusion sampling process")
    low_res_batch = low_res.unsqueeze(0).to(device)
    _, _, H, W = low_res_batch.shape
    pad_h, pad_w = (8 - H % 8) % 8, (8 - W % 8) % 8
    if pad_h or pad_w:
        low_res_batch = F.pad(low_res_batch, (0, pad_w, 0, pad_h), mode="reflect")
    generated_norm = trace_sampling(model, diffusion, low_res_batch, device)

    _section("DIAGNOSTIC 3: Final generated output (normalized)")
    _describe("Generated (normalized)", generated_norm)
    if torch.isnan(generated_norm).any():
        print("\nNaN values detected")
    if torch.isinf(generated_norm).any():
        print("\nInf values detected")

    _section("DIAGNOSTIC 4: Denormalization")
    gen_np = generated_norm[0, 0].cpu().numpy()
    true_np = true_high_res[0].cpu().numpy()
    gen_denorm, true_denorm = check_denormalization(gen_np, true_np)

    _section("DIAGNOSTIC 5: Visualization")
    save_diagnostic_figure(preprocessor, low_res, gen_np, true_np,
                           gen_denorm, true_denorm, output_path)

    _section("DIAGNOSTIC 6: Model weight statistics")
    report_final_layer(model)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)
