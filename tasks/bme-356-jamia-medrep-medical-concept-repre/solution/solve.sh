#!/bin/bash
set -euo pipefail
cd /workspace
cp "$(dirname "$(realpath "$0")")/align.py" .
sed -i '/^    def summarize/,$d' embeddings.py
echo '    from align import summarize' >> embeddings.py
sed -i '/^    def crosswalk/,$d' graph_model.py
echo '    from align import crosswalk' >> graph_model.py
