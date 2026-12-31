python3 - <<'PY'
p='survival.py'
s=open(p).read().replace('membership = expit(costs[1] - costs[0] + np.log(prior / (1 - prior)))','membership = np.clip(expit(costs[1] - costs[0] + np.log(prior / (1 - prior))), 1e-8, 1 - 1e-8)').replace('membership = expit(first - second)','membership = np.clip(expit(first - second), 1e-8, 1 - 1e-8)')
open(p,'w').write(s)
PY
