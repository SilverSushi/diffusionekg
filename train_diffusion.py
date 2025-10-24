import torch
import numpy as np
from diffusion_ecg import UNet1D, Diffusion

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Load ECG Data (assume pre-normalized) ---
train_data = np.load("data/train.npy")  # shape (N, L)
train_tensor = torch.tensor(train_data, dtype=torch.float32).unsqueeze(1).to(device)

# --- Initialize model ---
model = UNet1D().to(device)
diffusion = Diffusion(model, timesteps=1000, device=device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# --- Training loop ---
epochs = 10
batch_size = 32
for epoch in range(epochs):
    perm = torch.randperm(len(train_tensor))
    for i in range(0, len(train_tensor), batch_size):
        batch = train_tensor[perm[i:i+batch_size]]

        t = torch.randint(0, diffusion.timesteps, (batch.size(0),), device=device)
        loss = diffusion.p_losses(batch, t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch [{epoch+1}/{epochs}]  Loss: {loss.item():.6f}")