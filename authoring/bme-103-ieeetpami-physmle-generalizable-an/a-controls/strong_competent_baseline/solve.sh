#!/bin/sh
set -eu
cd /workspace
root=$(dirname "$(realpath "$0")")
sed -i '/^        raise NotImplementedError("spatial reconstruction")/,$d' MoE/Lora.py
cat "$root/reconstruction.py" >> MoE/Lora.py
sed -i '/^    raise NotImplementedError("measurement heads")/,$d' utils.py
cat "$root/heads.py" >> utils.py
