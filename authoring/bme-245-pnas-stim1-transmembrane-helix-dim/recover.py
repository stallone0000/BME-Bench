"""Extract literal extension tails from the recorded winning command without executing it."""
import ast,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
trial=Path(json.loads((root/'HARBOR-SOL62M-R0.json').read_text())['attempts'][0]['trial_dir'])
trace, = (trial/'agent/sessions').glob('*/*/*/*jsonl')
recovered=set()
for line in trace.open():
    payload=json.loads(line)['payload']
    if payload.get('type')=='item_completed' and 'write_text' in line:
        command=payload['item']['command'][2]
        script=command.split('\n',1)[1].split('\nPY\n')[0]
        for stmt in ast.parse(script).body:
            if isinstance(stmt,ast.Assign) and stmt.targets[0].id=='p':
                target=Path(ast.literal_eval(stmt.value.args[0])).name
            if isinstance(stmt,ast.Expr):
                assert stmt.value.func.attr=='write_text'
                raw=ast.literal_eval(stmt.value.args[0].right).encode()
                out=root/'a-controls/r0_winner'/target
                if '--write' in sys.argv:out.write_bytes(raw)
                assert raw==out.read_bytes()
                print(target,len(raw))
                recovered.add(target)
assert recovered=={"rcmodel.py","selector.py"}
