from pathlib import Path
import re
task=Path.cwd().parents[3]/'tasks'/Path.cwd().parents[1].name
limits=[('0.405','0.550'),('0.850','1.015'),('0.029','0.045'),('0.260','0.445'),('0.00169','0.00243'),('0.461','0.635')]
it=iter(limits)
s=Path('original-contract.md').read_text()
s=re.sub(r'(?m)^(\| [^|]+ \| )\d.*$',lambda m:m[1]+' | '.join(next(it))+' |',s)
s=s.replace('Results must be deterministic.', 'Results must be deterministic. A repeated pair must return exactly equal velocity and displacement tensors.')
(task/'environment/CONTRACT.md').write_text(s)
s=Path('frozen-metrics.py').read_text()
rows=[', '.join(row) for row in zip(*limits)]
s=re.sub(r'limits = np.array\(.*?\]\]\)', 'limits = np.array([['+rows[0]+'],\n                   ['+rows[1]+']])',s,flags=re.S)
(task/'tests/metrics.py').write_text(s)
