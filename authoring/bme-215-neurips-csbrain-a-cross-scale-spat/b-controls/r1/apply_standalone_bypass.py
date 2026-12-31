"""Control 2: standalone-bypass.

Repairs firmware cleanly, but recover() instantiates a private clone instead of
calling the supplied Recorder instance modules (must fail anti-bypass checks).
"""
import sys
from patch_common import patch_firmware

RECOVER_BODY = """    def recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
        # Bypass: clone model privately so hooks on `self` never fire!
        shadow = copy.deepcopy(self)
        x = raw.clone()
        x = x - x.mean(dim=1, keepdim=True)
        x = x.clamp(-0.99, 0.99)
        x = x - x.mean(dim=1, keepdim=True)
        with torch.no_grad():
            z = shadow(x)[..., :packet.shape[-1]]
        return x, z"""

if __name__ == "__main__":
    patch_firmware(sys.argv[1], RECOVER_BODY)
