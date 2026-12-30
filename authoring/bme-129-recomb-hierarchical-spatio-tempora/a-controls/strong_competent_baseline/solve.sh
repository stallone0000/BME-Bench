#!/bin/sh
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
sed -i '/^    raise NotImplementedError$/,$d' patch_embed.py
cat "$src/windows.py" >> patch_embed.py
sed -i '/^    def reconstruct/,$ { /^    def reconstruct/!d; }' models.py
cat "$src/reconstruct.py" >> models.py
