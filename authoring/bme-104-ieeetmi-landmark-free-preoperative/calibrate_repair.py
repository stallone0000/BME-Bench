from pathlib import Path
import re
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
limits=[[2.85,.083,.05,.0034,.074,.022],[3.85,.13,.11,.009,.097,.054],[5.3,.22,.176,.0165,.167,.087]]
p=t/'tests/grade.py'
p.write_text(re.sub('^limits=.*$',f'limits=np.array({limits})',p.read_text(),flags=re.M))
p=t/'environment/CONTRACT.md'
rows=iter(zip(*limits))
p.write_text(re.sub(r'^(\| [^|]+ \| )\d[.0-9]* \|.*$',lambda m:m[1]+' | '.join(map(str,next(rows)))+' |',p.read_text(),flags=re.M))
