from pathlib import Path
import sys, json,hashlib,shutil,re
t=Path(sys.argv[1])
src=Path(sys.argv[2])
c=t/'environment/CONTRACT.md'
s=c.read_text()
limits=json.loads(Path("limits.json").read_text())
for i,rows in enumerate(s.splitlines()[-6:]):
 s=s.replace(rows,rows.split('|')[0]+'|'+rows.split('|')[1]+'| '+str(limits[0][i])+' | '+str(limits[1][i])+' |')
c.write_text(s)
for k in range(12):
 shutil.copyfile(src/f'{k}.json', t/'tests'/f'{k}.json')
for dest in [t/'tests',Path('fresh')]:
 g=dest/'grade.py'
 text=g.read_text()
 for key,row in zip(['pooled','single'],limits):
  text=re.sub('^'+key+'=.*',key+'=np.array('+str(row)+')',text,flags=re.M)
 g.write_text(text)
 f=dest/'fixed.sha256'
 f.write_text(''.join(hashlib.sha256((t/'environment'/line.split()[1]).read_bytes()).hexdigest()+'  '+line.split()[1]+'\n' for line in f.read_text().splitlines()))
