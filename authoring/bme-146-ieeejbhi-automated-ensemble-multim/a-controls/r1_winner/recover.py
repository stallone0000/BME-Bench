"""Replay only literal file writes and patch data from the archived execution."""
import json, re, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
files = {'interpretability_vision.py': pathlib.Path(sys.argv[2]).read_text().splitlines()}
events = [json.loads(l)["payload"] for l in pathlib.Path(sys.argv[1]).read_text().splitlines()]
failed = {e["call_id"] for e in events if "apply_patch verification failed:" in str(e.get("output"))}
assert len(failed) == 1
for event in events:
    if event.get("call_id") in failed: continue
    s = event.get('input','')
    if "cat > src/" in s:
        name, body = re.search(r"cat > src/(\w+\.py) <<'PY'\n(.*?)\nPY",s,re.S).groups()
        files[name] = body.split('\n')
    for patch in re.findall(r'\*\*\* Begin Patch\n(.*?)\n\*\*\* End Patch',s,re.S):
        for block in patch.split('*** Update File: /workspace/src/')[1:]:
            name, *changes = block.rstrip('\n').splitlines()
            lines = files[name]
            pos = 0
            for hunk in '\n'.join(changes).split('@@\n')[1:]:
                rows = hunk.splitlines()
                old = [l[1:] for l in rows if l.startswith((' ','-'))]
                new = [l[1:] for l in rows if l.startswith((' ','+'))]
                matches = [i for i in range(pos,len(lines)) if lines[i:i+len(old)] == old]
                assert len(matches)==1, (name, matches,old)
                i = matches[0]
                lines[i:i+len(old)] = new
                pos = i+len(new)
for name, lines in files.items():
    (here/name).write_text('\n'.join(lines)+'\n')
