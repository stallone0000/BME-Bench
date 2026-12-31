#!/bin/bash
set -eu
# Same recovery engine, deployed through an independent entry point.
cd /workspace
cp utils_watch.py features.py
cp activity_combination_loader.py combine.py
sed -i 's/^def featureExtract(/def _window_features(/' features.py
cat /solution/separation.py >>features.py
sed -i '/^    def reconstruct/,$d' combine.py
sed 's/from utils_watch import/from features import/;s/^/    /' /solution/fusion.py >>combine.py
sed -i 's/from utils_watch import/from features import/;s/from activity_combination_loader import/from combine import/' runner.py
