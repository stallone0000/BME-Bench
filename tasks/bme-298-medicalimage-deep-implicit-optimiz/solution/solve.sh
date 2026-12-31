#!/bin/bash
set -eu
source_dir=$(dirname "$(realpath "$0")")
cd /workspace
cp "$source_dir/material.py" models/material.py
sed -i '/^    def forward(self, scan):/,$d' models/lku2d.py
cat >>models/lku2d.py <<'PY'
    def forward(self, scan):
        from .material import descriptors
        channels = torch.from_numpy(descriptors(scan)).permute(0, 3, 1, 2)
        return [F.avg_pool2d(channels, 2), channels]
PY
