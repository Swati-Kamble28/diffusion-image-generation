import torch


class DDPMSampler:
    def __init__(self, diffusion):
        self.diffusion = diffusion

    @torch.no_grad()
    def sample(self, model, image_size: int, batch_size: int, channels: int = 3):
        return self.diffusion.sample(model, image_size=image_size, batch_size=batch_size, channels=channels)


class DDIMSampler:
    def __init__(self, diffusion, eta: float = 0.0, sampling_steps: int = 50):
        self.diffusion = diffusion
        self.eta = eta
        self.sampling_steps = sampling_steps

    @torch.no_grad()
    def sample(self, model, image_size: int, batch_size: int, channels: int = 3):
        device = self.diffusion.device
        total_steps = self.diffusion.config.timesteps
        step_indices = torch.linspace(total_steps - 1, 0, self.sampling_steps, device=device).long()
        x = torch.randn((batch_size, channels, image_size, image_size), device=device)

        for i, t in enumerate(step_indices):
            t_batch = torch.full((batch_size,), int(t.item()), device=device, dtype=torch.long)
            pred_noise = model(x, t_batch)
            alpha_t = self.diffusion.alphas_cumprod[t]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

            x0_pred = (x - sqrt_one_minus_alpha_t * pred_noise) / (sqrt_alpha_t + 1e-8)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

            if i == len(step_indices) - 1:
                x = x0_pred
                continue

            t_prev = step_indices[i + 1]
            alpha_prev = self.diffusion.alphas_cumprod[t_prev]
            sigma = self.eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev))
            noise = torch.randn_like(x) if self.eta > 0 else torch.zeros_like(x)
            pred_dir = torch.sqrt(torch.clamp(1 - alpha_prev - sigma ** 2, min=0.0)) * pred_noise
            x = torch.sqrt(alpha_prev) * x0_pred + pred_dir + sigma * noise

        return torch.clamp(x, -1.0, 1.0)


class FastSampler:
    def __init__(self, diffusion, sampling_steps: int = 100):
        self.diffusion = diffusion
        self.sampling_steps = sampling_steps

    @torch.no_grad()
    def sample(self, model, image_size: int, batch_size: int, channels: int = 3):
        device = self.diffusion.device
        total_steps = self.diffusion.config.timesteps
        step_indices = torch.linspace(total_steps - 1, 0, self.sampling_steps, device=device).long()
        x = torch.randn((batch_size, channels, image_size, image_size), device=device)

        for t in step_indices:
            t_batch = torch.full((batch_size,), int(t.item()), device=device, dtype=torch.long)
            x = self.diffusion.p_sample(model, x, t_batch)

        return torch.clamp(x, -1.0, 1.0)


def build_sampler(name: str, diffusion, sampling_steps: int = 50):
    name = name.lower()
    if name == "ddpm":
        return DDPMSampler(diffusion)
    if name == "ddim":
        return DDIMSampler(diffusion, eta=0.0, sampling_steps=sampling_steps)
    if name in {"fast", "subsampled"}:
        return FastSampler(diffusion, sampling_steps=sampling_steps)
    raise ValueError(f"Unknown sampler: {name}")
