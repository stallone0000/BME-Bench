import json, shlex, sys
from pathlib import Path
a=Path(__file__).resolve().parent
dest=a/'a-controls/r0_winner'
src=a.parents[1]/'easy-pool'/(a.name+'__round-0')/'environment'
edits={}
for l in Path(sys.argv[1]).read_text().splitlines():
 d=json.loads(l)
 if d['type']=='item.completed' and d['item']['id'] in ['item_11','item_15','item_27','item_33']:
  edits[int(d['item']['id'][5:])]=shlex.split(d['item']['command'])[-1].splitlines()
cmd=['set -eu','cp '+str(src/'column.py')+' .']+edits[11][:349]+edits[15][:1]+edits[27][1:92]+edits[33][:48]+['test $(wc -c < column.py) = 20633','test $(wc -c < network.py) = 1372']
(dest/'edits.sh').write_text('\n'.join(cmd)+'\n')
