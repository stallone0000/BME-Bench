from pathlib import Path
import re,ast
for f in sorted(Path('verified').glob('*1.log')):
 rows=[]
 for l in f.read_text().splitlines():
    if re.match(r'^\d+ ',l):
        data=ast.literal_eval(l.split(' ',2)[2].replace('np.float64',''))
        rows.append(list(data['metrics'].values()))
 if not rows: continue
 print(f,len(rows))
 for j,z in enumerate(zip(*rows)):
    print(j,round(sum(z)/len(z),6),round(max(z),6),z.index(max(z)),round(1-max(z)/[.55,1,.0415,.42,.00243,.635][j],4))
