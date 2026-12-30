"""Reconstitute just the submitted source from the original tool calls."""
import json, sys
from pathlib import Path
calls = {s["step_id"]: s["tool_calls"][0]["arguments"]["input"]
         for s in json.load(open(sys.argv[1]))["steps"] if s.get("tool_calls")}
src = ""
for i in (10,11,12):
    chunk=calls[i].split("<<'EOF'\n")[1].split("\nEOF")[0]+"\n"
    assert '\\' not in chunk
    src+=chunk
for i in (30,38):
    for h in calls[i].split('@@\n')[1:]:
        lines=h.split('*** End Patch')[0].splitlines(keepends=True)
        old,new=[''.join(l[1:] for l in lines if l.startswith(sign)) for sign in '-+']
        assert src.count(old)==1
        src=src.replace(old,new)
Path("genome.cpp").write_text(src)
