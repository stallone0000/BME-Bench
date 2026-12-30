from pathlib import Path
import shutil
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
d=a/'a-controls/local_unwrap'
shutil.copytree(t/'solution',d,dirs_exist_ok=True)
p=d/'inverse.py'
s=p.read_text()
s=s[:s.index('    residuals = v')] + '''    # Nearest innovation for each phase difference against a common reference.
    gain = cov@H.T@precision
    return x + gain@v, cov - gain@S@gain.T
''' + s[s.index('\n\nclass Tracker:'):]
s=s.replace('OFFSETS = np.indices((3,)*7).reshape(7,-1).T.astype(float) - 1','')
s=s[:s.index('    # Resolve the lattice')]+s[s.index('    H = DIFF'):]
p.write_text(s)
