import numpy as np
from scipy import stats

RAIN_THRESHOLD = 0.1


def crop_to_common(a, b):
    h = min(a.shape[-2], b.shape[-2])
    w = min(a.shape[-1], b.shape[-1])
    return a[..., :h, :w], b[..., :h, :w]


def mean_power_spectrum(data):
    power = np.abs(np.fft.fft2(data)) ** 2
    return power.mean(axis=0) if power.ndim == 3 else power


def radial_profile(data):
    center = np.array(data.shape) // 2
    y, x = np.indices(data.shape)
    r = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2).astype(int)
    return np.bincount(r.ravel(), data.ravel()) / np.bincount(r.ravel())


def _masked_mean(values, mask):
    return float(np.mean(values[mask])) if mask.any() else 0.0


def calculate_metrics(gen_np, true_np, threshold=RAIN_THRESHOLD):
    gen_np, true_np = crop_to_common(gen_np, true_np)
    gen_flat, true_flat = gen_np.flatten(), true_np.flatten()

    metrics = {
        "rmse": float(np.sqrt(np.mean((true_flat - gen_flat) ** 2))),
        "mae": float(np.mean(np.abs(true_flat - gen_flat))),
        "bias": float(np.mean(gen_np - true_np)),
    }
    metrics["pearson_r"], metrics["pearson_p"] = stats.pearsonr(true_flat, gen_flat)
    metrics["spearman_r"], metrics["spearman_p"] = stats.spearmanr(true_flat, gen_flat)


    true_rain = true_np > threshold
    gen_rain = gen_np > threshold
    hits = np.sum(true_rain & gen_rain)
    misses = np.sum(true_rain & ~gen_rain)
    false_alarms = np.sum(~true_rain & gen_rain)
    correct_negatives = np.sum(~true_rain & ~gen_rain)

    metrics["pod"] = hits / (hits + misses) if (hits + misses) > 0 else 0
    metrics["far"] = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else 0
    metrics["csi"] = (hits / (hits + misses + false_alarms)
                      if (hits + misses + false_alarms) > 0 else 0)
    metrics["accuracy"] = (hits + correct_negatives) / true_rain.size

    metrics["spectral_correlation"] = np.corrcoef(
        mean_power_spectrum(gen_np).flatten(),
        mean_power_spectrum(true_np).flatten(),
    )[0, 1]

    metrics["mean_precip_true"] = _masked_mean(true_np, true_rain)
    metrics["mean_precip_gen"] = _masked_mean(gen_np, gen_rain)
    metrics["max_precip_true"] = float(np.max(true_np))
    metrics["max_precip_gen"] = float(np.max(gen_np))
    metrics["rain_fraction_true"] = float(np.mean(true_rain))
    metrics["rain_fraction_gen"] = float(np.mean(gen_rain))

    return metrics


def aggregate_metrics(all_metrics):
    aggregated = {}
    for key in all_metrics[0]:
        values = [m[key] for m in all_metrics]
        aggregated[key] = {
            "mean": np.mean(values),
            "std": np.std(values),
            "min": np.min(values),
            "max": np.max(values),
        }
    return aggregated


def print_metrics(aggregated):
    print(f"{'metric':<24}{'mean':>12}{'std':>12}{'min':>12}{'max':>12}")
    print("-" * 72)
    for key, s in aggregated.items():
        print(f"{key:<24}{s['mean']:>12.4f}{s['std']:>12.4f}{s['min']:>12.4f}{s['max']:>12.4f}")
