#!/bin/sh
set -eu
for f in sampling SAKE; do
sed -i '/^# Editable implementation below$/q' "$f.py"
cat "/solution/$f.inc" >> "$f.py"
done
