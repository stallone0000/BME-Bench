#!/bin/bash
set -eu
cd /workspace
cp "/controls/$1.py" decoder.py
sed -i '/^    # Receiver extension/,$d' backbone.py
cat >> backbone.py <<'PY'
    # Receiver extension
    def recover(self, received, indices, side, sigma):
        from decoder import recover
        return recover(self, received, indices, side, sigma)
PY
