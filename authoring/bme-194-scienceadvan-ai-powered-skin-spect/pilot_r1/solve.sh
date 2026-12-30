#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")/inverse.py" .
gcc -O3 -ffast-math -shared -fPIC "$(dirname "$0")/scan.c" -o /workspace/scan.so -lm
sed -i 's/raise NotImplementedError/from inverse import fit_lamp\n        return fit_lamp(self.optics)/' DataPath.py
sed -i 's/raise NotImplementedError/from inverse import restore\n        return restore(path, mixed, gain)/' run_parameter_images.py
