import json,shlex,sys
from pathlib import Path
a = Path(__file__).resolve().parent
out=a/'a-controls/r1_winner'
src=a.parents[1]/'easy-pool'/(a.name+'__round-1')/'environment'
edits={}
for row in Path(sys.argv[1]).read_text().splitlines():
    if not row.startswith('{"type"'): continue
    d=json.loads(row)
    if d['type']=='item.completed' and 'command' in d['item']:
        edits[int(d['item']['id'][5:])]=shlex.split(d['item']['command'])[-1].splitlines()
cmd=['set -eu','cp '+str(src/'column.py')+' .','mkdir -p tmp']
for i,num in [(6,293),(8,8),(23,3),(28,9),(31,12),(40,17),(46,2),(51,12),(55,37),(62,31)]:
    cmd.extend(edits[i][:num])
cmd+=['test $(wc -c < column.py) = 16438','test $(wc -c < network.py) = 2122','cmp -n 2660 tmp/column.fixed column.py']
(out/'edits.sh').write_text(('\n'.join(cmd)+'\n').replace('/tmp/', 'tmp/'))
