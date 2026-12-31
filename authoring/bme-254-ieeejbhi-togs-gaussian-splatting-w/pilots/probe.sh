#!/bin/bash
set -e
cd /workspace
sed -i '/raise NotImplementedError/d' scene/gaussian_model.py gaussian_renderer/__init__.py
cat /p/fit >> scene/gaussian_model.py
cat /p/prepare >> gaussian_renderer/__init__.py
cp /p/adjoint.cpp .
PYTHONPATH=/workspace:/tests python3 /p/evaluate.py "$@"
