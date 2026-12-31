from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]
trial=next((root/'synth/harbor-jobs/bme-sol-bme-224-ieeejbhi-singlem-r0-a1-1798701925').glob('*__LziNZmR'))
src=root/'easy-pool'/(Path(__file__).parent.name+'__round-0')/'environment'
items=[json.loads(l)['payload'].get('item',{}) for l in next((trial/'agent/sessions').rglob('*.jsonl')).read_text().splitlines()]
cmds=[i for i in items if i.get('type')=='CommandExecution']
before=cmds[19]['aggregated_output']
a=(src/'adapter.py').read_text().split('    def pack(self, x):')[0]+before[before.index('    def pack(self, x):'):before.index('        representations = self.DimRedLayer(features)')]
m=(src/'model.py').read_text().split('    def receive(self, x):')[0]+before[before.index('    def receive(self, x):'):before.index('total 12848')]
m=m.replace("    def receive(self, x):\n","    def receive(self, x):\n"+next(json.loads(line)["payload"]["input"].split("\n+")[1].split("\n")[0] for line in next((trial/"agent/sessions").rglob("*.jsonl")).read_text().splitlines() if "*** Update File: model.py" in line and json.loads(line)["payload"].get("type")=="custom_tool_call")+"\n")
# Apply only the logged final string edits in an isolated namespace
script=cmds[23]['command'][-1].split('s=p.read_text()\n')[1].split('p.write_text(head+tail)')[0]
import ast
assert all(isinstance(n,(ast.Assign,ast.AugAssign)) for n in ast.parse(script).body)
ns={'s':a,'__builtins__':{'len':len}}
exec(script,ns)
a=ns['head']+ns['tail']
print(len(a),len(m.encode()))
assert len(a)==14686 and len(m.encode())==12639
assert ''.join(a.splitlines(True)[61:205])==cmds[24]['aggregated_output'].split('\n',1)[1]
out=Path(__file__).parent/'a-controls/r0_winner'
(out/'adapter.py').write_text(a)
(out/'model.py').write_text(m)
