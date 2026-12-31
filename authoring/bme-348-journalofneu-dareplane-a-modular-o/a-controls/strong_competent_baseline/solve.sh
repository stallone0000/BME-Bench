#!/bin/bash
set -eu
source_dir=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^# Editable methods below/,$d' speller.py
echo '# Editable methods below' >> speller.py
cat "$source_dir/decoder.py" >> speller.py
