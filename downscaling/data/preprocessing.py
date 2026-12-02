import numpy as np


class PrecipDataPreprocessor:

    def __init__(self, coarsen_factor=10):
        self.coarsen_factor = coarsen_factor

    def coarsen_spatial(self, data: np.ndarray, factor: int) -> np.ndarray:
        squeeze = data.ndim == 2
        if squeeze:
            data = data[np.newaxis, :]

        T, H, W = data.shape
        data = data[:, : (H // factor) * factor, : (W // factor) * factor]

        coarsened = data.reshape(T, H // factor, factor, W // factor, factor).mean(axis=(2, 4))
        return coarsened.squeeze(0) if squeeze else coarsened

    def normalize_precip(self, data: np.ndarray, method="log"):
        if method == "log":
            return np.log1p(data)
        if method == "sqrt":
            return np.sqrt(data)
        if method == "standard":
            return (data - np.mean(data)) / (np.std(data) + 1e-8)
        return data

    def denormalize_precip(self, data: np.ndarray, method="log"):
        if method == "log":
            return np.expm1(data)
        if method == "sqrt":
            return data ** 2

        return data

    def create_patches(self, high_res: np.ndarray, low_res: np.ndarray,
                       patch_size: int = 240, stride: int = 120,
                       return_time_idx: bool = False):
        f = self.coarsen_factor
        assert patch_size % f == 0 and stride % f == 0, \
            f"patch_size ({patch_size}) and stride ({stride}) must be multiples of {f}"
        assert patch_size % 8 == 0, "patch_size must be divisible by 8 for the UNet"

        T, H, W = high_res.shape
        low_patch_size = patch_size // f

        high_patches, low_patches, time_idx = [], [], []

        for t in range(T):
            for i in range(0, H - patch_size + 1, stride):
                for j in range(0, W - patch_size + 1, stride):
                    high_patch = high_res[t, i:i + patch_size, j:j + patch_size]

                    li, lj = i // f, j // f
                    low_patch = low_res[t, li:li + low_patch_size, lj:lj + low_patch_size]


                    if high_patch.max() > 0.1:
                        high_patches.append(high_patch)
                        low_patches.append(low_patch)
                        time_idx.append(t)

        out = (np.array(high_patches), np.array(low_patches))
        if return_time_idx:
            return out + (np.array(time_idx),)
        return out
