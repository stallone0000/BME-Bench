#!/bin/bash
sed -i '/    # Extension/,$d' fusion.py
cat >>fusion.py <<'PY'
    # Extension
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        ratio = (scan / atlas).flatten(1).median(1).values
        delta = scan / ratio.clamp_min(.5)[:, None, None, None] - atlas
        return delta.clamp(-1,1), noise[:, None, None, None].expand_as(delta)
PY
sed -i '/    # Extension/,$d' branches.py
cat >>branches.py <<'PY'
    # Extension
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        return local, local
PY
