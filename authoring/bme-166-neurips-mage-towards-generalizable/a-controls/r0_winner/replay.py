"""Replay the original solver's source edits in a copy of the starter directory."""
from pathlib import Path
import sys, json, shlex, subprocess
wanted=[4,5,17,19,23,28]
items=[json.loads(l)["payload"] for l in next(Path(sys.argv[1]).rglob("*.jsonl")).open()]
calls=[i["input"] for i in items if i.get("type")=="custom_tool_call"]
for i in wanted:
    s=calls[i].split('cmd:`')[1].split('`,yield')[0].replace('\\\\','\\')
    if i==4:
        s=s[s.index("cat > eeg_receiver"):]
    s=s.rsplit('\nPY\n',1)[0]+'\nPY\n'
    subprocess.run(["bash","-ec",s],check=True)
