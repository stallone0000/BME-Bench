cat > /workspace/bench.py <<'PY'
import numpy as np
def recover(rgb):
    return -np.nan_to_num(rgb[...,1].mean((1,2)))
PY
python3 -m py_compile /workspace/bench.py
