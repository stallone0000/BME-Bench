#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/    # BEGIN EXTENSION/,$d' syn.py
cat "$here/extension.inc" >> syn.py
