"""Extract only source edits from the successful trial, no commands from the benchmark scripts."""
import hashlib, json, shlex, sys
from pathlib import Path
src=Path(sys.argv[1])
out=Path(__file__).parent
actions={}
for line in src.read_text().splitlines():
    if line.startswith('{"type":"item.completed"'):
        item=json.loads(line)['item']
        if item['type']=='command_execution' and item['exit_code']==0:
            actions[int(item['id'][5:])]=shlex.split(item["command"])[-1]
edits={18:None,22:'make -C',29:'make -C',31:None,34:'python3 smoke/',49:'cd src &&',60:'# Benchmark script',63:'make -C',68:'make -C',84:'make -C',90:"sed -n '350",96:'make -C',115:'make -C'}
print('sha256 codex.txt',hashlib.sha256(src.read_bytes()).hexdigest())
with (out/'install.sh').open('w') as f:
    print('#!/bin/bash\nset -eu\ncd /workspace',file=f)
    for key,stop in edits.items():
        block=actions[key]
        if stop:
            block=block[:block.index('\n'+stop)]
        print('# item_'+str(key),block,sep='\n',file=f)
    print('make -C src clean && make -C src -j2',file=f)
