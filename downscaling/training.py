import os

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .checkpoint import build_diffusion, build_model


def validate(model, diffusion, val_loader, device):
    model.eval()
    losses = []
    gen = torch.Generator(device=device).manual_seed(1234)

    with torch.no_grad():
        for low_res, high_res in val_loader:
            low_res = low_res.to(device)
            high_res = high_res.to(device)

            B = high_res.shape[0]
            t = torch.randint(0, diffusion.num_timesteps, (B,), device=device,
                              dtype=torch.long, generator=gen)
            noise = torch.randn(high_res.shape, device=device, generator=gen)
            x_t = diffusion.q_sample(high_res, t, noise)

            losses.append(F.mse_loss(model(x_t, t, low_res), noise).item())

    return float(np.mean(losses))


def train_downscaler(train_loader, val_loader,
                     num_epochs=config.NUM_EPOCHS,
                     learning_rate=config.LEARNING_RATE,
                     device="cuda",
                     checkpoint_path=config.CHECKPOINT_PATH):
    model = build_model(device)
    diffusion = build_diffusion(model, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_epochs)

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        train_losses = []
        for low_res, high_res in train_loader:
            loss = diffusion.train_step(low_res.to(device), high_res.to(device), optimizer)
            train_losses.append(loss)

        avg_train_loss = float(np.mean(train_losses))
        avg_val_loss = validate(model, diffusion, val_loader, device)

        print(f"Epoch {epoch + 1}/{num_epochs}  train {avg_train_loss:.6f}  val {avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_val_loss,
            }, checkpoint_path)

        scheduler.step()

    return model, diffusion
