"""Check the anonymous build against the private, read-only release checkpoint."""
from pathlib import Path
import hashlib
import torch
from model import Config, EEGEncoder

torch.manual_seed(0)
checkpoint = torch.load("/checkpoint.pt", map_location="cpu", weights_only=True)
config = Config()
model = EEGEncoder(config)
state = checkpoint.get("encoder_state_dict", checkpoint)
model.load_state_dict(state, strict=True)
raw = b''.join(t.detach().numpy().astype('<f4', copy=False).tobytes()
               for t in model.state_dict().values())
assert raw == Path('weights.bin').read_bytes()
print(len(raw)//4, "floats", len(state), "state entries", hashlib.sha256(raw).hexdigest())
