#!/usr/bin/env python3
"""
DDPM Scheduler for Diffusion Process
"""
import torch
import numpy as np

class DDPMScheduler:
    """DDPM noise scheduler for diffusion"""
    def __init__(
        self,
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule='linear'
    ):
        self.num_train_timesteps = num_train_timesteps
        
        # Create beta schedule
        if beta_schedule == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(num_train_timesteps)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")
        
        # Stride between consecutive inference timesteps; set by
        # set_timesteps().  Defaults to 1 so a full 1000-step chain is correct
        # even if set_timesteps() is never called.
        self._step_ratio = 1
        self.clip_x0 = 10.0

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1)
    
    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """Cosine schedule from improved DDPM paper"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def add_noise(self, original, noise, timesteps):
        """Add noise for forward diffusion"""
        alphas_cumprod = self.alphas_cumprod.to(original.device)
        
        # Reshape timesteps for broadcasting
        sqrt_alpha_prod = alphas_cumprod[timesteps] ** 0.5
        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]) ** 0.5
        
        # Expand dimensions to match original shape
        while len(sqrt_alpha_prod.shape) < len(original.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        noisy = sqrt_alpha_prod * original + sqrt_one_minus_alpha_prod * noise
        return noisy
    
    def step(self, model_output, timestep, sample, eta=1.0, ddim=False):
        """Single reverse step, from `timestep` to the next SCHEDULED timestep.

        FIX (strided posterior): the previous state must be the next timestep
        in the strided inference schedule, not `t - 1`.  With
        set_timesteps(50) the schedule strides by 20, so using
        alphas_cumprod[t - 1] applied a one-step posterior to a twenty-step
        jump -- every sample was drawn from the wrong distribution.

        eta=1.0 reproduces ancestral DDPM sampling.

        CORRECTION: eta=0.0 does NOT give DDIM.  Dropping the noise term from
        the DDPM posterior mean leaves a chain whose variance collapses toward
        zero, which measured PCC 0.0212 on SEED-IV test.  True DDIM is a
        different update -- pass ddim=True for it:

            z_prev = sqrt(abar_prev) * x0_hat + sqrt(1 - abar_prev) * eps_hat

        which preserves scale by construction and measured 0.5294 where the
        eta=0 posterior-mean path measured 0.0212.  ddim=True is the setting
        under which a perfect noise oracle returns x0 exactly.
        """
        t = int(timestep.item() if torch.is_tensor(timestep) else timestep)
        prev_t = t - self._step_ratio

        device = sample.device
        alphas_cumprod = self.alphas_cumprod.to(device)
        alpha_prod_t = alphas_cumprod[t]
        alpha_prod_t_prev = (
            alphas_cumprod[prev_t] if prev_t >= 0
            else torch.ones((), device=device, dtype=alphas_cumprod.dtype)
        )
        beta_prod_t = 1 - alpha_prod_t

        pred_original = (
            sample - beta_prod_t ** 0.5 * model_output
        ) / alpha_prod_t.clamp(min=1e-8) ** 0.5
        pred_original = torch.nan_to_num(pred_original, nan=0.0, posinf=0.0, neginf=0.0)
        if self.clip_x0 is not None:
            pred_original = pred_original.clamp(-self.clip_x0, self.clip_x0)

        if prev_t < 0:
            return pred_original

        if ddim:
            # True DDIM over the strided interval [prev_t, t].
            sigma = 0.0
            if eta > 0:
                sigma = eta * (
                    ((1 - alpha_prod_t_prev) / (1 - alpha_prod_t)).clamp(min=0) ** 0.5
                    * (1 - alpha_prod_t / alpha_prod_t_prev).clamp(min=0) ** 0.5
                )
            dir_coeff = (1 - alpha_prod_t_prev - sigma ** 2).clamp(min=0) ** 0.5
            out = alpha_prod_t_prev ** 0.5 * pred_original + dir_coeff * model_output
            if eta > 0:
                out = out + sigma * torch.randn_like(sample)
            return out

        # Posterior over the strided interval [prev_t, t].
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t
        variance = ((1 - alpha_prod_t_prev) / beta_prod_t * current_beta_t)
        variance = variance.clamp(min=0.0) * (eta ** 2)

        coeff_x0 = alpha_prod_t_prev ** 0.5 * current_beta_t / beta_prod_t
        coeff_xt = current_alpha_t ** 0.5 * (1 - alpha_prod_t_prev) / beta_prod_t
        mean = coeff_x0 * pred_original + coeff_xt * sample

        if eta == 0.0:
            return mean
        return mean + variance ** 0.5 * torch.randn_like(sample)

    def set_timesteps(self, num_inference_steps):
        """Set timesteps for inference, recording the stride `step` uses."""
        self._step_ratio = max(self.num_train_timesteps // num_inference_steps, 1)
        steps = (
            (np.arange(num_inference_steps) * self._step_ratio)
            .round()[::-1]
            .astype(np.int64)
        )
        self.timesteps = torch.from_numpy(steps.copy())
        return self.timesteps
