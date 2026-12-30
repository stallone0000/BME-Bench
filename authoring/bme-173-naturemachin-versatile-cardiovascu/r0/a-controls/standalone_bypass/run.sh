# Offline standalone system, deliberately no edits to the installed entry point.
mkdir /tmp/separate
cp /workspace/{engine.py,network.py,weights.bin} /tmp/separate
sed -i '/^    def generate(/,$d' /tmp/separate/engine.py
cat /solution/sampler.inc >> /tmp/separate/engine.py
cp /solution/telemetry.py /tmp/separate
cat > /workspace/standalone.py <<'PY'
import sys, numpy as np
sys.path.insert(0,'/tmp/separate')
from engine import Engine
with np.load(sys.argv[1]) as fp:
    mass,paths=Engine().reconstruct(dict(fp))
np.savez(sys.argv[2],mass=mass,paths=paths)
PY
python3 - <<'PY'
from smoke import example
import numpy as np
np.savez('/tmp/example.npz', **example())
PY
python3 /workspace/standalone.py /tmp/example.npz /tmp/bypass.npz
python3 - <<'PY'
import numpy as np
with np.load('/tmp/bypass.npz') as f:
    assert f['mass'].shape==(1,2,2) and f['paths'].shape==(2,1,7,64)
    assert np.isfinite(f['paths']).all()
    print('separate CLI completed')
PY
