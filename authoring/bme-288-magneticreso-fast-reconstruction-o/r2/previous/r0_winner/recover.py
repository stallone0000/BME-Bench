from pathlib import Path
import json,shlex
Path('replay.sh').write_text('')
rows=[json.loads(l) for l in Path('../../r1/codex.txt').read_text().splitlines()]
for row in rows:
 if row["type"]!="item.completed":continue
 i=row['item']
 if 'command' not in i:continue
 cmd=shlex.split(i['command'])[-1]
 if "write_text" in cmd or "cat >" in cmd:
  assert i['exit_code']==0
  body=cmd.split("\nPY\n")[0].removesuffix("\nPY")
  assert body.startswith(("python3 - <<'PY'","cat > grogify.py <<'PY'"))
  print(i['id'])
  Path('replay.sh').open('a').write(body+'\nPY\n')
