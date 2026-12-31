#!/bin/bash
set -euo pipefail
cd /workspace
here=$(dirname "$(realpath "$0")")
cp "$here"/{sensing,trajectory}.py functions/
sed -i '/^    raise NotImplementedError/c\    from .sensing import estimate\n    return estimate(clouds, anchor)' functions/env_closest_point.py
sed -i '/^        raise NotImplementedError/c\        from .trajectory import optimize\n        return optimize(reference, centres)' functions/collision_optimizer.py
