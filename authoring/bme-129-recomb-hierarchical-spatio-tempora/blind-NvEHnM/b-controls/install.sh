#!/bin/bash
set -eu
case "$1" in
nop) exit 0;;
tamper) echo "# modified" >> rotary.py; exit 0;;
standalone) cp /controls/standalone.py .; python3 -c 'import standalone'; exit 0;;
esac
sed -i '/^    def reconstruct/,$ { /^    def reconstruct/!d; }' models.py
cat /controls/"$1" >> models.py
sed -i '/^def windows/,$ { /^def windows/!d; }' patch_embed.py
cat /controls/windows >> patch_embed.py
