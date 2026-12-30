"""A schema check on eight constant frames."""
import numpy as np
import torch
from spatial import SpatialAttentionHead
from temporal import PulseTracker
from core import Readout

torch.manual_seed(0)
frames = np.broadcast_to([.5, .4, .3, .5, .4, .3, .005, .3], (8,8,8,8)).copy()
with torch.no_grad():
    head = SpatialAttentionHead(8).eval()
    tracker = PulseTracker(4).eval()
    logits = np.stack([head(row.copy()) for row in frames]).astype(float)
    assert logits.shape == (8,8,8) and np.isfinite(logits).all()
    features, _ = Readout().double()(torch.tensor(frames), torch.tensor(logits))
    results = np.stack([tracker(x.copy()) for x in features.numpy()]).astype(float)
    assert results.shape == (8,2) and np.isfinite(results).all()
print("Interface OK")
