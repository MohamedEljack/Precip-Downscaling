import torch
import torch.nn.functional as F


class DiffusionDownscaler:

    def __init__(self, model, num_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                 device="cuda", upscale_factor=10):
        self.model = model
        self.num_timesteps = num_timesteps
        self.device = device
        self.upscale_factor = upscale_factor

        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)


        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)


        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef1 = (
            torch.sqrt(self.alphas_cumprod_prev) * self.betas / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            torch.sqrt(self.alphas) * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )


        self.clamp_min = 0.0
        self.clamp_max = 6.0

    @staticmethod
    def _extract(a, t):
        return a[t][:, None, None, None]

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        return (self._extract(self.sqrt_alphas_cumprod, t) * x_0
                + self._extract(self.sqrt_one_minus_alphas_cumprod, t) * noise)

    def predict_x0(self, x_t, t, predicted_noise):
        x_0 = ((x_t - self._extract(self.sqrt_one_minus_alphas_cumprod, t) * predicted_noise)
               / self._extract(self.sqrt_alphas_cumprod, t))
        return torch.clamp(x_0, self.clamp_min, self.clamp_max)

    def p_sample(self, x_t, t, low_res):
        predicted_noise = self.model(x_t, t, low_res)
        x_0_pred = self.predict_x0(x_t, t, predicted_noise)

        if t[0] == 0:
            return x_0_pred

        mean = (self._extract(self.posterior_mean_coef1, t) * x_0_pred
                + self._extract(self.posterior_mean_coef2, t) * x_t)
        var = self._extract(self.posterior_variance, t)
        return mean + torch.sqrt(var) * torch.randn_like(x_t)

    def _init_noise(self, low_res):
        B, C, H, W = low_res.shape
        f = self.upscale_factor
        return torch.randn(B, C, H * f, W * f, device=self.device)

    @torch.no_grad()
    def sample(self, low_res, num_samples=1):
        self.model.eval()
        x_t = self._init_noise(low_res)
        B = low_res.shape[0]
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((B,), t, device=self.device, dtype=torch.long)
            x_t = self.p_sample(x_t, t_batch, low_res)
        return torch.clamp(x_t, self.clamp_min, self.clamp_max)

    @torch.no_grad()
    def ddim_sample(self, low_res, steps=50, eta=0.0):
        self.model.eval()
        x_t = self._init_noise(low_res)
        B = low_res.shape[0]
        ts = torch.linspace(self.num_timesteps - 1, 0, steps, device=self.device).long()

        for k, t in enumerate(ts):
            t_batch = torch.full((B,), int(t), device=self.device, dtype=torch.long)
            eps = self.model(x_t, t_batch, low_res)
            x0 = self.predict_x0(x_t, t_batch, eps)

            if k == len(ts) - 1:
                x_t = x0
                break

            t_prev = ts[k + 1]
            abar_t = self.alphas_cumprod[t]
            abar_prev = self.alphas_cumprod[t_prev]
            sigma = eta * torch.sqrt((1 - abar_prev) / (1 - abar_t) * (1 - abar_t / abar_prev))


            eps = (x_t - torch.sqrt(abar_t) * x0) / torch.sqrt(1 - abar_t)
            dir_xt = torch.sqrt(torch.clamp(1 - abar_prev - sigma ** 2, min=0.0)) * eps
            x_t = torch.sqrt(abar_prev) * x0 + dir_xt + sigma * torch.randn_like(x_t)

        return torch.clamp(x_t, self.clamp_min, self.clamp_max)

    def train_step(self, low_res, high_res, optimizer):
        self.model.train()
        optimizer.zero_grad()

        B = high_res.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=self.device, dtype=torch.long)
        noise = torch.randn_like(high_res)
        x_t = self.q_sample(high_res, t, noise)

        loss = F.mse_loss(self.model(x_t, t, low_res), noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        return loss.item()
