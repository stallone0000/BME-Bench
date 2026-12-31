#!/bin/bash
set -eu
cd /workspace
sed -i '/^        raise NotImplementedError/,$d' model.py
cat "$(dirname "$(realpath "$0")")/encoder" >> model.py
