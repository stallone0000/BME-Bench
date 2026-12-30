#!/bin/sh
set -eu
root=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^    def recover(/,$ { /^    def recover(/!d; }' MoE/Lora.py
cat "$root/reconstruction.inc" >> MoE/Lora.py
sed -i '/^def measure(/,$ { /^def measure(/!d; }' utils.py
cat "$root/heads.inc" >> utils.py
