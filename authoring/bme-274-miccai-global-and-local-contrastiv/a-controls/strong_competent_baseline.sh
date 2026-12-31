#!/bin/bash
set -eu
cp /controls/strong_beats.py form_ed_ed_patches.py
sed -i '/raise NotImplementedError/d' EmbeddingsReduction.py
cat /controls/strong_project.py >>EmbeddingsReduction.py
