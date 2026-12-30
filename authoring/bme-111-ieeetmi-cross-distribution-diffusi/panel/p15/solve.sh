#!/bin/bash
set -eu
src=$(cd "$(dirname "$0")" && pwd)
cd /workspace
cp "$src/detector.py" .
if ! grep -q '^def recover(' leapCT.py; then
    sed -i 's/return x, self.response.d, self.response.b, 0, 1\.$/return recover(self, x, stage)/' leapCT.py
    printf '\n\n' >> leapCT.py
    cat "$src/recover.py" >> leapCT.py
fi
