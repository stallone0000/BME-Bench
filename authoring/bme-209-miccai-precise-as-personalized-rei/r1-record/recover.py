import json, re, sys
from pathlib import Path

dest = Path(__file__).parent / 'a-controls/r0_winner'
trace = next(Path(sys.argv[1]).glob('agent/sessions/*/*/*/*.jsonl'))
for line in trace.read_text().splitlines():
    item = json.loads(line)['payload']
    if item.get('type') != 'custom_tool_call':
        continue
    src = item['input']
    for name, body in re.findall(r"cat > afa/(\w+\.py) <<'PY'\n(.*?)\nPY\n", src, re.S):
        (dest/name).write_text(body+'\n')
    if 'tools.apply_patch' in src:
        name = src.split('*** Update File: afa/')[1].splitlines()[0]
        code = (dest/name).read_text()
        for hunk in src.split('*** End Patch')[0].split('@@\n')[1:]:
            before = ''.join(s[1:] for s in hunk.splitlines(True) if s[0] != '+')
            after = ''.join(s[1:] for s in hunk.splitlines(True) if s[0] != '-')
            assert code.count(before)==1
            code = code.replace(before,after)
        (dest/name).write_text(code)
