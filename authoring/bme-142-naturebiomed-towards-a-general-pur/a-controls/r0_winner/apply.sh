#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(realpath "$0")")/reconstruction.py" /workspace/reconstruction.py
python3 - <<'PYEOF'
from pathlib import Path
path = Path('/workspace/volume.py')
before = path.read_bytes().split(b'    def forward_decoder(self, y, packet):', 1)[0]
path.write_bytes(before + (
    b'    def forward_decoder(self, y, packet):\n'
    b'        from reconstruction import recover\n\n'
    b'        fields = torch.from_numpy(recover(y.numpy(), packet))\n'
    b'        return self.patchify(fields[:, None])\n'
))
PYEOF
