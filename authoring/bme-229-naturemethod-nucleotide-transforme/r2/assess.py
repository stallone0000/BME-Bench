from header import *
import sys
for a in sys.argv[1:]:
 if not Path(a+'/results.json').exists():continue
 d=json.loads(Path(a+'/results.json').read_text())
 for y,l in zip(('pooled','worst'),scores(a)):
    print(a,y,' '.join(f'{v/.805:.4f}' for v in l),d['counts']['pass'])
