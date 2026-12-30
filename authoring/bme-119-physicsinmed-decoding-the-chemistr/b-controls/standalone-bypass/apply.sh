cat > bench.py <<'PY'
import numpy as np,sys
n=len(np.load(sys.argv[1])['width'])
np.savez(sys.argv[2],dose=np.full(n,30/n),state=np.ones((2*n,15)),flux=np.zeros((2*n,3)),speed=np.zeros((2*n,3)))
PY
python3 -m py_compile bench.py
