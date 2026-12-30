from pathlib import Path
import json,shlex
a=Path(__file__).resolve().parent.parent
trial=Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
for line in (trial/'agent/codex.txt').read_text().splitlines():
    d=json.loads(line)
    x=d.get("item",{})
    if d["type"]=="item.completed" and "command" in x:
        c=shlex.split(x["command"])[2]
        if c.startswith("python3 - ") and "p='src/" in c or "src/mutate.cpp <<" in c:
            assert x['exit_code']==0
            (a/'r2'/x['id']).write_text(c.split('\nmake')[0]+'\n')
