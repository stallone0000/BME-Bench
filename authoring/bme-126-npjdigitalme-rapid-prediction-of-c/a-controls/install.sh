#!/bin/bash
set -eu
cd /workspace
for f in integral_transform.py predict.py; do sed -i '/# EDIT BELOW/q' "$f"; done
cat /controls/edges.inc >> integral_transform.py
printf '    def estimate(self):\n        return recover(Field(self.case, self.coeff))\n\n' >> predict.py
cat /controls/forward.inc "/controls/$1.inc" >> predict.py
