"""Supply the feature extractor for the scalar organ heads."""
import numpy as np


class Encoder:
    def forward(self, x, volume):
        """Return [acquisition, organ, feature] for the fixed training loop."""
        raise NotImplementedError
