"""Control 2b: Valid prefix, ignores all observations and returns nominal mean + zero clocks."""

EXTENSION_CODE = r'''
class PosteriorEncoder(nn.Module):
    def forward(self, case):
        z = np.array(case["mean"], dtype=np.float64, copy=True)
        clocks = np.zeros((6, 2), dtype=np.float64)
        return z, clocks
'''
