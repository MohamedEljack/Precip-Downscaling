import argparse

from downscaling import config
from downscaling.diagnostics import run_diagnostics


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose sampling and denormalization.")
    parser.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    parser.add_argument("--max-files", type=int, default=None,
                        help="Use only the first N local files for a faster run.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_diagnostics(checkpoint_path=args.checkpoint, max_files=args.max_files)
