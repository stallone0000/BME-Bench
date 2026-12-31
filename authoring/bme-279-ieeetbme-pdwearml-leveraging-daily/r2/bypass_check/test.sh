set -e
export PYTHONPATH=/tests:/workspace
cd /workspace
cat >/tmp/predict.py <<'PY'
import numpy as np, sys
from runner import process
from workloads import generate_triplet
for regime in range(4):
    for fs in (100,200):
        raw, _=generate_triplet(regime, 400, fs)
        y=process(raw,fs)
        name=f'/tmp/{regime}_{fs}.npy'
        if sys.argv[1]=='save':
            np.save(name,y)
        else:
            assert np.array_equal(y,np.load(name))
            print('Matched',regime,fs)
PY
python3 /tmp/predict.py save
sed -i 's/from features import/from utils_watch import/;s/from combine import/from activity_combination_loader import/' runner.py
bash /solution/solve.sh
python3 /tmp/predict.py compare
