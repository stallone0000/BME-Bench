#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")/classical.py" models/
sed -i '/raise NotImplementedError/c\        from .classical import pose\n        return pose(frame)' models/matching.py
sed -i '/raise NotImplementedError/c\        from .classical import refine\n        return refine(frame,initial)' models/deform.py
