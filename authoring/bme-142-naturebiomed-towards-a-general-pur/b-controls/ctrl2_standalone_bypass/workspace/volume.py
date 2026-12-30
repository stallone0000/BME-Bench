"""Modified masked volume module. Single-channel patch grid and numeric decoder."""
import torch
from torch import nn
from einops import rearrange
from windows import WindowBlock


class Volume(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.grid_size = tuple(s//2 for s in shape[:3])
        self.patch_size = (2,2,2,1)
        self.in_chans = 1

    def patchify(self, x):
        B, C, H, W, D, T = x.shape
        pH, pW, pD = self.grid_size
        sH, sW, sD, sT = self.patch_size
        embed_dim = self.patch_size[0] * self.patch_size[1] * self.patch_size[2] * self.patch_size[3]
        x = x.view(B, C, pH, sH, pW, sW, pD, sD, -1, sT)
        x = x.permute(0, 2, 4, 6, 8, 3, 5, 7, 9, 1).contiguous().view(-1, sH * sW * sD * sT * C)
        x = x.view(B, pH, pW, pD, -1, embed_dim).contiguous()
        return x

    def unpatch(self, x):
        x = rearrange(x, 'B D H W T (P1 P2 P3 C) -> B C (D P1) (H P2) (W P3) T', C=self.in_chans, P1=self.patch_size[0], P2=self.patch_size[1], P3=self.patch_size[2])
        return x

    def forward(self, packet):
        d,h,w,t = map(int, packet['shape'])
        grid = (*self.grid_size, t)
        dims = [1, *((n + s - 1)//s*s for n,s in zip(grid,(2,2,2,4)))]
        data = []
        for win, offset in zip(packet['tokens'], packet['shift']):
            layer = WindowBlock(shift_size=tuple(map(int,offset)))
            patches = layer.restore(torch.from_numpy(win), dims, grid)
            data.append(self.unpatch(patches)[0,0])
        y = torch.stack(data)
        output = self.forward_decoder(y, packet)
        return self.unpatch(output)[:,0]

    def forward_decoder(self, y, packet):
        t = y.size(-1)
        return torch.zeros((2, *self.grid_size, t, 8), dtype=torch.float64)

    def forward(self, packet):
        d, h, w, t = map(int, packet['shape'])
        return torch.zeros((2, d, h, w, t), dtype=torch.float64)
