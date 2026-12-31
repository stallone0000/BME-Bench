"""Tile-resolution port of the frame stem. All time axes run forward."""
import numpy as np


class FusionStem:
    alpha = beta = 0.5

    def stem11(self, x):
        return 4*x

    def stem12(self, x):
        # Centered curvature of the four adjacent increments.
        a, b, c, d = np.split(x, 4, axis=1)
        return (a+b-c-d)/24

    def stem21(self, x):
        return x

    def stem22(self, x):
        return x

    def forward(self, x):
        N, D, C, H, W = x.shape
        x1 = np.concatenate([x[:,:1,:,:,:],x[:,:1,:,:,:],x[:,:D-2,:,:,:]],1)
        x2 = np.concatenate([x[:,:1,:,:,:],x[:,:D-1,:,:,:]],1)
        x3 = x
        x4 = np.concatenate([x[:,1:,:,:,:],x[:,D-1:,:,:,:]],1)
        x5 = np.concatenate([x[:,2:,:,:,:],x[:,D-1:,:,:,:],x[:,D-1:,:,:,:]],1)
        x_diff = self.stem12(np.concatenate([x2-x1,x3-x2,x4-x3,x5-x4],2).reshape(N * D, 12, H, W))
        x3 = x3.reshape(N * D, C, H, W)
        x = self.stem11(x3)


        x_path1 = self.alpha*x + self.beta*x_diff
        x_path1 = self.stem21(x_path1)

        x_path2 = self.stem22(x_diff)
        x = self.alpha*x_path1 + self.beta*x_path2

        return x


class AttentionMask:
    def forward(self, x):
        xsum = np.sum(x, axis=3, keepdims=True)
        xsum = np.sum(xsum, axis=4, keepdims=True)
        xshape = x.shape
        return x / xsum * xshape[3] * xshape[4] * 0.5


def encode(rgb):
    log_rgb = np.log(rgb.transpose(0, 3, 1, 2))[None]
    return FusionStem().forward(log_rgb).transpose(0, 2, 3, 1).copy()


def pool(fields):
    # Time, region, feature, row, column
    tiles = fields.reshape(len(fields), 2, 2, 2, 2, 2)
    tiles = tiles.transpose(0, 1, 3, 5, 2, 4).reshape(len(fields), 4, 2, 2, 2)
    value, confidence = tiles[:, :, :1], tiles[:, :, 1:]
    mask = AttentionMask().forward(confidence)
    return (2*value*mask).mean((3, 4))[:, :, 0], confidence.mean((2, 3, 4))


# --- editable extension ---
"""Adaptive optical extension for the frame stem."""
import numpy as np


def calibrate(tokens):
    # Return local optical pulse estimates and attention strengths.
    raise NotImplementedError
