import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import AttentionBlock, ResidualBlock, SinusoidalPositionEmbeddings


class UNetDiffusion(nn.Module):

    def __init__(self, low_res_channels=1, high_res_channels=1,
                 base_channels=64, channel_mult=(1, 2, 4, 8),
                 num_res_blocks=2, time_emb_dim=256):
        super().__init__()

        self.num_res_blocks = num_res_blocks

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        self.low_res_encoder = nn.Sequential(
            nn.Conv2d(low_res_channels, base_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
        )

        self.init_conv = nn.Conv2d(high_res_channels, base_channels, 3, padding=1)


        self.encoder_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        in_ch = base_channels

        for i, mult in enumerate(channel_mult):
            out_ch = base_channels * mult

            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                level_blocks.append(ResidualBlock(in_ch, out_ch, time_emb_dim))
                in_ch = out_ch
            self.encoder_blocks.append(level_blocks)

            if i < len(channel_mult) - 1:
                self.downsample.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            else:
                self.downsample.append(nn.Identity())


        self.middle = nn.Sequential(
            ResidualBlock(in_ch, in_ch, time_emb_dim),
            AttentionBlock(in_ch),
            ResidualBlock(in_ch, in_ch, time_emb_dim),
        )


        self.decoder_blocks = nn.ModuleList()
        self.upsample = nn.ModuleList()

        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = base_channels * mult

            for j in range(num_res_blocks + 1):

                block_in = in_ch + out_ch if j == 0 else out_ch
                self.decoder_blocks.append(ResidualBlock(block_in, out_ch, time_emb_dim))
                in_ch = out_ch

            if i < len(channel_mult) - 1:
                self.upsample.append(nn.ConvTranspose2d(out_ch, out_ch, 4, stride=2, padding=1))
            else:
                self.upsample.append(nn.Identity())

        self.final = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, high_res_channels, 3, padding=1),
        )

    def forward(self, x_t, t, low_res):
        t_emb = self.time_mlp(t)

        low_res_up = F.interpolate(low_res, size=x_t.shape[-2:], mode="bilinear", align_corners=False)
        h = self.init_conv(x_t) + self.low_res_encoder(low_res_up)

        skips = []
        for level_blocks, down in zip(self.encoder_blocks, self.downsample):
            for block in level_blocks:
                h = block(h, t_emb)
            skips.append(h)
            h = down(h)

        for layer in self.middle:
            h = layer(h, t_emb) if isinstance(layer, ResidualBlock) else layer(h)

        block_idx = 0
        for up in self.upsample:
            for j in range(self.num_res_blocks + 1):
                if j == 0 and skips:
                    h = torch.cat([h, skips.pop()], dim=1)
                h = self.decoder_blocks[block_idx](h, t_emb)
                block_idx += 1
            h = up(h)

        return self.final(h)
