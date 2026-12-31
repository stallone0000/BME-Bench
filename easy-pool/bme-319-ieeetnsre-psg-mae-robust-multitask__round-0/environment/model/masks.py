import torch

def generate_masks(num_channels, seq_length, num_patches=10, num_masked_channels=2):
    patch_length = seq_length // num_patches
    mask1 = torch.ones((num_channels, seq_length))

    for i in range(num_patches):
        start_idx = i * patch_length
        end_idx = start_idx + patch_length
        masked_channels = torch.randperm(num_channels)[:num_masked_channels]
        for channel in masked_channels:
            mask1[channel, start_idx:end_idx] = 0

    mask2 = 1 - mask1
    return mask1, mask2
