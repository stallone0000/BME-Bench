#!/bin/bash
set -eu
cp /controls/decoupled_or_static/static.py .
sed -i '/        n, m =/,+1c\        from static import match\n        return match(batch)' approximation.py
sed -i 's/return p.mean.*/return p.median(0).values.expand(len(batch["x"]),-1)/' refinement.py
