#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def forward_decoder/,$d' volume.py
cat >> volume.py <<'PY'
    def forward_decoder(self, y, packet):
        from inverse import recover
        fields = recover(y.numpy(), packet)
        return self.patchify(torch.from_numpy(fields[:,None]).contiguous())
PY
cp "$(dirname "$(realpath "$0")")/inverse.py" .
