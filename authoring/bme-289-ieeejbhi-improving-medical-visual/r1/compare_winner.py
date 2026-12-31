from pathlib import Path
import json,sys,shlex,difflib
lines=[]
for row in Path(sys.argv[1]).read_text().splitlines():
    event=json.loads(row)
    item=event.get("item",{})
    if event['type']!='item.started' or 'phantom.py' not in item.get("command",""): continue
    print(item["id"])
    for line in shlex.split(item['command'])[2].splitlines():
        if line.startswith(('PYTHONPATH=', 'for s in ', "sed -i 's/sample",'python3 smoke','OPENBLAS_NUM','python3 -m py_compile')): break
        lines.append(line)
recovered=Path("recover.sh").read_text().splitlines()
assert lines==recovered, list(difflib.unified_diff(lines,recovered))[:15]
print("Edit commands agree with both logs.")
