#!/bin/bash
set -eu
cd /workspace
cp /solution/inverse.py .
sed -i '/        n, m =/,+1c\        from inverse import track, interpolate\n        batch["state"] = track(batch)\n        return torch.from_numpy(interpolate(*batch["state"][:2]))' approximation.py
sed -i '/        a = batch/,+2c\        from inverse import refine\n        return torch.from_numpy(refine(batch))' refinement.py
