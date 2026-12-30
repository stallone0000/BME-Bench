from pathlib import Path
import json,sys,subprocess
a=Path(__file__).resolve().parents[1]
d=a/'a-controls/r0_winner'
base=a.parents[1]/'easy-pool'/(a.name+'__round-0')/'environment/src'
for line in next(Path(sys.argv[1]).glob('agent/sessions/**/*.jsonl')).read_text().splitlines():
 e=json.loads(line)['payload']
 if e.get('type')not in ('function_call','custom_tool_call'):continue
 s=e.get('arguments',e.get('input'))
 if 'sed -i' in s:
  n=s.split('src/')[1].split('.')[0]+'.cpp'
  head=(base/n).read_text().split('#include "kernel.hpp"')[0]+'#include "kernel.hpp"\n'
  body=s.split("<<'EOF'\n")[1].split('\nEOF')[0]
  (d/n).write_text(head+body+'\n')
 if 'tools.apply_patch(' in s:
  p=s.split('`')[1].replace('/workspace/src/','')
  subprocess.run(['apply_patch'],cwd=d,input=p,text=True,check=True)
