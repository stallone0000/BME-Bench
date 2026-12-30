python3 - <<'PY'
from pathlib import Path
p = Path('cluster.py')
s = p.read_text()
s = s.replace('''    metric = (activity_response.T @ activity_response) / (stages * .0134**2)''','''    # Scale each error family by its acceptance limit and average over stages.
    metric = (activity_response.T @ activity_response) / (stages * .0134**2)''')
s = s.replace('''        variance = max(weights @ np.sum(distance**2, axis=1), 1e-300)''','''        variance = max(weights @ np.sum(distance**2, axis=1), 1e-150)''')
s = s.replace('''def _improve_panel(metric, groups, target, masses, ids, population):
    count, replicas = groups.shape
    size = len(ids)''','''def _improve_panel(metric, groups, target, masses, ids, population):
    count = len(groups)
    size = len(ids)''')
s = s.replace('''        extended = population[:, None] - slopes * amounts
        diagonal = inverse.diagonal()[:size, None] + slopes**2 / curvature
        score =''','''        extended = population[:, None] - slopes * amounts
        diagonal = inverse.diagonal()[:size, None] + slopes**2 / curvature
        # Score every one-frame exchange after refitting the populations.
        score =''')
s = s.replace("options={'ftol': 1e-10, 'maxiter': 55}", "options={'ftol': 1e-8, 'maxiter': 32}")
p.write_text(s)
PY
python3 smoke.py
ls -la
