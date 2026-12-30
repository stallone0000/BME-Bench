#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(realpath "$0")")/reconstruction.py" .
sed -i '/^    def forward_decoder(self, y, packet):/,$d' volume.py
cat >> volume.py <<'PY'
    def forward_decoder(self, y, packet):
        from reconstruction import reconstruct_fields

        fields = reconstruct_fields(y.detach().numpy(), packet)
        return self.patchify(torch.from_numpy(fields[:, None]))
PY
