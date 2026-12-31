#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src"/{conditioning,acquisition}.py .
sed -i '/raise NotImplementedError("acquisition recovery")/c\        from acquisition import recover\n        return recover(k, shot, sigma)' models.py
sed -i '/raise NotImplementedError("cine conditioning")/c\        from conditioning import condition\n        return condition(self, xt_1, xt_2, level)' general.py
