#!/bin/bash
set -euo pipefail
here="$(dirname "$(realpath "$0")")"
cd /workspace
cp "$here/estimate.py" .
sed -i '/raise NotImplementedError/c\        from estimate import recover\n        return recover(case)' modules.py
