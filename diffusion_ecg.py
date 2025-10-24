import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Simple 1D U-Net for ECG ---
class UNet1D(nn.Module):
    def __init__(self, channels=1, base_dim=64):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv1d(channels, base_dim, 3, 1, 1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv1d(base_dim, base_dim*2, 3, 2, 1), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv1d(base_dim*2, base_dim*4, 3, 2, 1), nn.ReLU())

        self.dec1 = nn.Sequential(nn.ConvTranspose1d(base_dim*4, base_dim*2, 4, 2, 1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.ConvTranspose1d(base_dim*2, base_dim, 4, 2, 1), nn.ReLU())
        self.out = nn.Conv1d(base_dim, channels, 3, 1, 1)

    def forward(self, x, t_emb):
        # add time embedding as conditioning (optional: simple scaling)
        t = t_emb.view(-1, 1, 1)
        x = x + t

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        d1 = self.dec1(e3)
        d2 = self.dec2(d1 + e2)
        out = self.out(d2 + e1)
        return out


# --- Diffusion Utilities ---
class Diffusion(nn.Module):
    def __init__(self, model, timesteps=1000, device="cpu"):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.device = device

        # linear beta schedule
        self.betas = torch.linspace(1e-4, 0.02, timesteps).to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
    
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha = torch.sqrt(self.alphas_cumprod[t])[:, None, None]
        sqrt_one_minus = torch.sqrt(1 - self.alphas_cumprod[t])[:, None, None]
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    def p_losses(self, x_start, t):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        predicted_noise = self.model(x_noisy, t.float() / self.timesteps)
        return F.mse_loss(predicted_noise, noise)