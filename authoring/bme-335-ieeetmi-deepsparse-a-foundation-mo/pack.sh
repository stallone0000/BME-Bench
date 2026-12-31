#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-335-ieeetmi-deepsparse-a-foundation-mo
for stem in oracle strong; do
 dest=../../tasks/$id/solution
 [[ $stem = strong ]] && dest=a-controls/strong_competent_baseline
 mkdir -p "$dest"
 {
 echo '#!/bin/bash
set -eu
cd /workspace
sed -i "/^    # Extension/,$ d" encoder.py point_decoder.py
cat >>encoder.py <<'"'"'PY'"'"
 cat "${stem}1" common.py
 echo "PY
cat >>point_decoder.py <<'PY'"
 cat "${stem}2"
 echo PY
 } > "$dest"/solve.sh
 if [[ $stem = strong ]]; then
    sed -i "s/ndimage.laplace(a,mode=.constant.)/tv_div(a)/" "$dest"/solve.sh
    echo "cat >>encoder.py <<'PY'" >> "$dest"/solve.sh
    cat tv.py >> "$dest"/solve.sh
    echo PY >> "$dest"/solve.sh
 fi
 chmod +x "$dest"/solve.sh
done
