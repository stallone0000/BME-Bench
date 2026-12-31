from pathlib import Path
import shutil
task = Path('../../tasks')/Path.cwd().name
s=(task/'solution/tracker.py').read_text()
old=(Path('../../easy-pool')/(task.name+'__round-1')/'solution/tracker.py').read_text()
def save(name,source):
    p=Path('a-controls')/name
    p.mkdir(exist_ok=True)
    shutil.copy(task/'solution/solve.sh',p)
    (p/'tracker.py').write_text(source)
# Profile a common displacement to classify delayed packets. Then use
# independent heavy-tailed marker errors with a marginal variance floor.
i=s.index('    radius = max')
j=s.index('def fit')
raw=old[old.index('    d2 = np.sum(r*r'):old.index('def fit')]
save('strong_competent_baseline',s[:i]+'''    sigma = np.hypot(sigma,1.4)
'''+raw+s[j:])
save('fixed_mount',s.replace('        cross(j,slice(3),lever[:,j])',''))
save('distal_only',s.replace('steps[:,3:6]*S[3]/S[6]', 'np.zeros_like(steps[:,3:6])'))
