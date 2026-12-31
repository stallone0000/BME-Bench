#!/bin/bash
set -eu
cd /workspace
cp /controls/robust.py /controls/horizon.py functions/
sed -i '/^    raise NotImplementedError/c\    from .robust import track\n    return track(reference,clouds,anchor)' functions/env_closest_point.py
sed -i '/^        raise NotImplementedError/c\        from .horizon import optimize\n        return optimize(reference,centres)' functions/collision_optimizer.py
