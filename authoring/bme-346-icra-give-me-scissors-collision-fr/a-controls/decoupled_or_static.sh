#!/bin/bash
set -eu
cd /workspace
cp /controls/robust.py functions/
sed -i '/^    raise NotImplementedError/c\    from .robust import track\n    return track(reference,clouds,anchor)' functions/env_closest_point.py
sed -i '/^        raise NotImplementedError/c\        return reference.copy()' functions/collision_optimizer.py
