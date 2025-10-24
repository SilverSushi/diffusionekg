import numpy as np

# Load the multimodal dataset
data = np.load("dataset/PPG_ECG_processed/multimodal_segments.npy")

# Extract ECG channel (channel 0)
ecg_data = data[:, 0, :]  # shape: (6389, 1250)

# Save to new .npy file
np.save("dataset/PPG_ECG_processed/ecg_only.npy", ecg_data)

print("Saved ECG-only data:", ecg_data.shape)