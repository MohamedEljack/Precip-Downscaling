from datetime import datetime

import torch


START_DATE = datetime(2024, 6, 1)
END_DATE = datetime(2024, 6, 7)
DATA_DIR = "mrms_data"
COARSEN_FACTOR = 10
PATCH_SIZE = 240
PATCH_STRIDE = PATCH_SIZE // 2
TRAIN_FRACTION = 0.8
MAX_GRID_SIZE = 2048


MODEL_KWARGS = dict(
    low_res_channels=1,
    high_res_channels=1,
    base_channels=64,
    channel_mult=(1, 2, 4, 8),
    num_res_blocks=2,
)
NUM_TIMESTEPS = 1000


BATCH_SIZE = 8
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4


CHECKPOINT_PATH = "checkpoints/best_diffusion_downscaler.pth"
OUTPUT_DIR = "outputs"


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
