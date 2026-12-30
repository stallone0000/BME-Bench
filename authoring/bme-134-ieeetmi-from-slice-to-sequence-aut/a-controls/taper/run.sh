#!/bin/bash
set -eu
cd /workspace
for name in decoder evaluation_hook; do
    sed -i '/^# === EDIT BELOW ===/q' "$name.py"
done
cat /controls/taper/fit.py >>decoder.py
sed '/for m,i in enumerate(valid):/i\        widths=(path[:,3:5]-path[:,1:3]).mean(1)\n        if len(path)>=3 and widths[-1]<.84*widths.max() and widths[-1]<widths[-2]*.91:\n            continue' /controls/taper/link.py >> evaluation_hook.py
