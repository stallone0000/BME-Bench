#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src"/{infer,reduce}.py .
sed -i '/^        raise NotImplementedError/c\        from infer import estimate\n        return estimate(panel)' dataset.py
sed -i '/^        raise NotImplementedError/c\        from reduce import compress\n        return compress(panel, evidence)' model.py
