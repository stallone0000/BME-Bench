from torch import nn


class CNNLSTMDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, radar, quiet, kernel, count):
        # EDIT BELOW
        return radar, quiet, kernel, count
