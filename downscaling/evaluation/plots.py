import os

import matplotlib.pyplot as plt
import numpy as np

from .metrics import crop_to_common, radial_profile

RAIN_THRESHOLD = 0.1
PRECIP_LABEL = "Precipitation (mm/hr)"


def _title(ax, text):
    ax.set_title(text, fontsize=12, fontweight="bold")


def _field(fig, ax, field, title, vmax, cmap="Blues", vmin=0, label=PRECIP_LABEL):
    im = ax.imshow(field, cmap=cmap, vmin=vmin, vmax=vmax)
    _title(ax, title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, label=label)


def _scatter(ax, true_np, gen_np):
    mask = (true_np > RAIN_THRESHOLD) | (gen_np > RAIN_THRESHOLD)
    ax.scatter(true_np[mask].flatten(), gen_np[mask].flatten(), alpha=0.3, s=1, c="blue")
    max_val = max(np.max(true_np), np.max(gen_np))
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect match")
    ax.set_xlabel("True Precipitation (mm/hr)", fontsize=10)
    ax.set_ylabel("Generated Precipitation (mm/hr)", fontsize=10)
    _title(ax, "Scatter Plot (Rain pixels only)")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _histogram(ax, true_np, gen_np):
    bins = np.linspace(0, max(np.max(true_np), np.max(gen_np)), 50)
    ax.hist(true_np[true_np > RAIN_THRESHOLD].flatten(), bins=bins, alpha=0.5,
            label="True", density=True, color="blue")
    ax.hist(gen_np[gen_np > RAIN_THRESHOLD].flatten(), bins=bins, alpha=0.5,
            label="Generated", density=True, color="orange")
    ax.set_xlabel(PRECIP_LABEL, fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    _title(ax, "Intensity Distribution (Rain pixels)")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _spectrum(ax, true_np, gen_np):
    power_true = np.abs(np.fft.fftshift(np.fft.fft2(true_np))) ** 2
    power_gen = np.abs(np.fft.fftshift(np.fft.fft2(gen_np))) ** 2
    prof_true = radial_profile(power_true)
    prof_gen = radial_profile(power_gen)
    freq = np.arange(len(prof_true))

    ax.loglog(freq[1:], prof_true[1:], label="True", linewidth=2)
    ax.loglog(freq[1:], prof_gen[1:], label="Generated", linewidth=2)
    ax.set_xlabel("Spatial Frequency", fontsize=10)
    ax.set_ylabel("Power", fontsize=10)
    _title(ax, "Power Spectrum")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _zoom(fig, ax, true_np, gen_np, vmax):
    h, w = true_np.shape
    y0, x0 = h // 4, w // 4
    size = min(256, h // 2, w // 2)

    combined = np.hstack([true_np[y0:y0 + size, x0:x0 + size],
                          gen_np[y0:y0 + size, x0:x0 + size]])
    im = ax.imshow(combined, cmap="Blues", vmin=0, vmax=vmax)
    ax.axvline(size, color="red", linewidth=2, linestyle="--")
    _title(ax, "Zoomed Detail (True | Generated)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, label=PRECIP_LABEL)


def _cross_section(ax, true_np, gen_np, horizontal):
    if horizontal:
        idx = true_np.shape[0] // 2
        true_line, gen_line = true_np[idx, :], gen_np[idx, :]
        title = f"Horizontal Cross-Section (Row {idx})"
    else:
        idx = true_np.shape[1] // 2
        true_line, gen_line = true_np[:, idx], gen_np[:, idx]
        title = f"Vertical Cross-Section (Column {idx})"

    ax.plot(true_line, label="True", linewidth=2, alpha=0.7)
    ax.plot(gen_line, label="Generated", linewidth=2, alpha=0.7)
    ax.set_xlabel("Pixel Position", fontsize=10)
    ax.set_ylabel(PRECIP_LABEL, fontsize=10)
    _title(ax, title)
    ax.legend()
    ax.grid(True, alpha=0.3)


def visualize_sample(low_np, gen_np, true_np, save_path="outputs/evaluation_comparison.png"):
    gen_np, true_np = crop_to_common(gen_np, true_np)
    vmax = max(np.max(true_np), np.max(gen_np))

    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

    _field(fig, fig.add_subplot(gs[0, 0]), low_np, "Low Resolution Input\n(Coarsened)", vmax)
    _field(fig, fig.add_subplot(gs[0, 1]), true_np, "True High Resolution\n(Ground Truth)", vmax)
    _field(fig, fig.add_subplot(gs[0, 2]), gen_np, "Generated High Resolution\n(Model Output)", vmax)
    _field(fig, fig.add_subplot(gs[0, 3]), gen_np - true_np, "Error\n(Generated - True)",
           vmax / 2, cmap="RdBu_r", vmin=-vmax / 2, label="Error (mm/hr)")

    _scatter(fig.add_subplot(gs[1, 0]), true_np, gen_np)
    _histogram(fig.add_subplot(gs[1, 1]), true_np, gen_np)
    _spectrum(fig.add_subplot(gs[1, 2]), true_np, gen_np)
    _zoom(fig, fig.add_subplot(gs[1, 3]), true_np, gen_np, vmax)

    _cross_section(fig.add_subplot(gs[2, :2]), true_np, gen_np, horizontal=True)
    _cross_section(fig.add_subplot(gs[2, 2:]), true_np, gen_np, horizontal=False)

    plt.suptitle("Precipitation Downscaling Model Evaluation",
                 fontsize=16, fontweight="bold", y=0.995)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_quick_comparison(low_np, true_np, gen_np, save_path="outputs/downscaling_result.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [(low_np, "Low Resolution Input"),
              (true_np, "True High Resolution"),
              (gen_np, "Generated High Resolution")]
    for ax, (field, title) in zip(axes, panels):
        ax.imshow(field, cmap="Blues", vmin=0, vmax=10)
        ax.set_title(title)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
