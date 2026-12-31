import torch
from network.backbone import load_receiver, encode
from network.model import DenseHead

torch.manual_seed(0)
with torch.no_grad():
    rx, state = load_receiver()
    head = DenseHead().eval()
    head.load_state_dict(state)
    ids = torch.tensor([1, 7, 12])
    lost = torch.zeros((1, 3, 8), dtype=torch.bool)
    z = encode(rx, torch.zeros(1, 3, 200), ids, lost)
    print('tokens', tuple(z.shape), flush=True)
    result = head(z, ids, lost, torch.zeros(2, 9, 13, 200, dtype=torch.float64))
    assert result.shape == (1, 12, 200) and torch.isfinite(result).all()
    print('interface OK')
