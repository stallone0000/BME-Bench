# Run from the benchmark root
from pathlib import Path
import ast
here=Path(__file__).resolve().parent
exec((here/'cmds-r1.py').read_text())
src=Path('easy-pool')/(here.name+'__round-1')/'environment'
out=here/'a-controls/r1_winner'
out.mkdir(exist_ok=True)
m=(src/'model.py').read_text().split('        """Map a batch')[0]
m+=''.join(line[1:] for line in cmds[39]['aggregated_output'].splitlines(True) if line.startswith('+ ') )
s=(src/'adapter.py').read_text().split('    def pack(self, x):')[0]
s+='    def pack(self, x):'+cmds[22]['aggregated_output'].split('    def pack(self, x):')[-1]
print(len(s.splitlines()))
for i in (26,33,35,37,44,46,52):
 c=cmds[i]['command'][-1].split("<<'PY'\n")[1].split('\nPY\n')[0]
 tree=ast.parse(c)
 tree.body=[n for n in tree.body if not any(isinstance(q,ast.Name) and q.id=='open' for q in ast.walk(n))]
 for n in ast.walk(tree):
    if isinstance(n,ast.Call):
        assert isinstance(n.func,ast.Attribute) and n.func.attr in ('index','replace','split','rstrip','find'),ast.dump(n)
 ns={'__builtins__':{},'s':s}
 exec(compile(tree,'edits','exec'),ns)
 s=ns['s']
 print(i,len(s.splitlines()),len(s))
 if i==35: assert len(s.encode())==19783
 if i==37: assert len(s.splitlines())==421
assert len(m.encode())==12665
for name,data in [('model',m),('adapter',s)]:
 ast.parse(data)
 (out/(name+'.py')).write_text(data)
