import torch
import torch.nn as nn

class PatchEmbedSpatioTemporal(nn.Module):
    def __init__(self, num_node, num_frame, patch_size, patch_size_t, in_chans, embed_dim, norm_layer=None, bias=True):
        super().__init__()

        pz = (patch_size, patch_size, patch_size_t)
        self.conv = nn.Conv3d(in_channels=in_chans, out_channels=embed_dim, kernel_size=pz, stride=pz, bias=bias)
        self.norm_layer = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.num_patches = (num_node // patch_size) ** 2 * (num_frame // patch_size_t)

    def forward(self, x):
        # x: B 1 H W T
        x = self.conv(x)
        x = self.norm_layer(x)  # BN
        return x.permute(0, 2, 3, 4, 1)  # B H W T C



def windows(blocks, mean, sd, width):
    """Return clean Pearson matrices of all complete windows."""
    raise NotImplementedError
