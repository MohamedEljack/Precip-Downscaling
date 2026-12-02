import os

from torch.utils.data import DataLoader

from downscaling import config
from downscaling.data import (
    MRMSDownloader,
    PrecipDataPreprocessor,
    build_datasets,
    load_precip_array,
)
from downscaling.evaluation.plots import save_quick_comparison
from downscaling.training import train_downscaler


def main():
    device = config.get_device()

    downloader = MRMSDownloader(output_dir=config.DATA_DIR)
    files = sorted(downloader.download_hourly_precip(config.START_DATE, config.END_DATE))
    data = load_precip_array(files, downloader)

    train_dataset, val_dataset = build_datasets(data)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    _, diffusion = train_downscaler(train_loader, val_loader, device=device)

    low_res, high_res = next(iter(val_loader))
    low_res = low_res[:1].to(device)
    generated = diffusion.sample(low_res)

    to_mmhr = PrecipDataPreprocessor(config.COARSEN_FACTOR).denormalize_precip
    save_quick_comparison(
        to_mmhr(low_res[0, 0].cpu().numpy(), "log"),
        to_mmhr(high_res[0, 0].numpy(), "log"),
        to_mmhr(generated[0, 0].cpu().numpy(), "log"),
        save_path=os.path.join(config.OUTPUT_DIR, "downscaling_result.png"),
    )


if __name__ == "__main__":
    main()
