#!/bin/sh
set -eu
src=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^    raise NotImplementedError$/,$d' patch_embed.py
cat "$src/windows.inc" >> patch_embed.py
sed -i '/^    def reconstruct/,$d' models.py
cat "$src/reconstruct.inc" >> models.py
