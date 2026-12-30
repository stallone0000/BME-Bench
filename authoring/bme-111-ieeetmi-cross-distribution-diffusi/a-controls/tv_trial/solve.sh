#!/bin/bash
set -eu
cd /workspace
src=$(cd "$(dirname "$0")" && pwd)
cp "$src/detector.py" .
sed -i 's/return x, self.response.d, self.response.b, 0, 1./return recover(self, x, stage)/' leapCT.py
printf '\n\n' >> leapCT.py
cat "$src/recover.py" >> leapCT.py
