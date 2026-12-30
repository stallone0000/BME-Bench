#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
sed -i '/# === CINE EXTENSION ===/q' component.py
cat "$here/extension.inc" >> component.py
