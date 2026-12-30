#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")/inverse.py" .
gcc -O3 -ffast-math -shared -fPIC "$(dirname "$0")/scan.c" -o /workspace/scan.so -lm
sed -i 's/raise NotImplementedError/from inverse import reconstruct\n        gain, self.tissue = reconstruct(self)\n        return gain/' DataPath.py
sed -i 's/raise NotImplementedError/from inverse import endpoints\n        return endpoints(path.tissue)/' run_parameter_images.py
