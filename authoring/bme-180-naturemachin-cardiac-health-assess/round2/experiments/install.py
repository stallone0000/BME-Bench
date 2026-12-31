from pathlib import Path
s=Path('../a-controls/strong_competent_baseline/estimator.py').read_text()
s=s.replace('def decode',Path('filter.py').read_text()+'def decode')
s=s.replace('return loss+(.018 if switched else 0.),x','return loss+(.018 if switched else 0.),x,normal').replace('score,x = fit','score,x,normal = fit').replace('choices.append((score,p,x))','choices.append((score,p,x,normal))').replace('_,p,x = min','_,p,x,normal = min')
s=s.replace('    amp = 1.', '''    cov = np.linalg.solve(normal,np.eye(25)[:,21:23].copy())*.047**2
    condition(head,x,cov,missing)
    amp = 1.''')
s=s.replace('from functools import lru_cache\n','').replace('import numpy as np','from functools import lru_cache\nimport numpy as np')
Path('../../../tasks/bme-180-naturemachin-cardiac-health-assess/solution/estimator.py').write_text(s)
