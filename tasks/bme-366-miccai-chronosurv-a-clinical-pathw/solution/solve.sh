#!/bin/bash
set -eu
cd /workspace
sed -i '/# SITE EXTENSIONS/q' pathway.py
cat "$(dirname "$0")/extensions" >> pathway.py
