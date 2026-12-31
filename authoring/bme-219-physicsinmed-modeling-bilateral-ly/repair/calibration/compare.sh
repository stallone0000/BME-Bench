#!/bin/bash
set -e
bash /solution/solve.sh
sed 's/202612300/8172631/' /out/profile.py >/tmp/stress.py
export PYTHONPATH=/workspace:/tests
sed -i 's/\.02 \* self.bath/.5 * self.k * self.bath/;s/\.36 \* self.k/.5 * self.k/' planning.py
python3 /tmp/stress.py >/out/second.tsv
