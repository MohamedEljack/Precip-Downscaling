import torch

from . import config
from .diffusion import DiffusionDownscaler
from .models import UNetDiffusion


def build_model(device):
    return UNetDiffusion(**config.MODEL_KWARGS).to(device)


def build_diffusion(model, device):
    return DiffusionDownscaler(
        model,
        num_timesteps=config.NUM_TIMESTEPS,
        device=device,
        upscale_factor=config.COARSEN_FACTOR,
    )


def load_trained_model(checkpoint_path=config.CHECKPOINT_PATH, device="cpu"):
    model = build_model(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, build_diffusion(model, device), checkpoint
