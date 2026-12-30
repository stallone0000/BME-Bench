#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(realpath "$0")")"
sed -i '/^        raise NotImplementedError/,$d' models/matching.py models/deform.py
cat "$src/match_impl" >> models/matching.py
cat "$src/deform_impl" >> models/deform.py
cp "$src"/fit.py models/
