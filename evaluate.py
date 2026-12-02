import argparse
import os

from downscaling import config
from downscaling.data import (
    MRMSDownloader,
    build_datasets,
    list_local_files,
    load_precip_array,
)
from downscaling.evaluation import PrecipitationEvaluator, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained downscaling model.")
    parser.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    files = list_local_files(config.DATA_DIR, max_files=args.max_files)
    data = load_precip_array(files, MRMSDownloader(output_dir=config.DATA_DIR))
    _, val_dataset = build_datasets(data)

    device = config.get_device()
    evaluator = PrecipitationEvaluator(checkpoint_path=args.checkpoint, device=device)

    low_res, true_high_res = val_dataset[0]
    low_res = low_res.unsqueeze(0).to(device)
    true_high_res = true_high_res.unsqueeze(0).to(device)
    generated = evaluator.generate_samples(low_res)
    evaluator.visualize_sample(
        low_res, generated, true_high_res,
        save_path=os.path.join(config.OUTPUT_DIR, "evaluation_comparison.png"),
    )

    metrics = evaluator.evaluate_dataset(val_dataset, num_samples=args.num_samples)
    print_metrics(metrics)


if __name__ == "__main__":
    main()
