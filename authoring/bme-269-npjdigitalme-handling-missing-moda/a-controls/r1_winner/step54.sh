python3 - <<'PY'
p='survival.py'
s=open(p).read().replace('    if np.array_equal(central, local):\n        return np.clip(x, -12, 12)\n','')
open(p,'w').write(s)
PY
