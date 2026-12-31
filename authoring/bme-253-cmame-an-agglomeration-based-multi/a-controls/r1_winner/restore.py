"""Replay just the source edits in the archived completed commands."""
from pathlib import Path
import json, shlex, ast, subprocess
base=Path('../../../..')
log=next(base.glob('synth/harbor-jobs/bme-sol-bme-253-cmame-an-agglome-r1-a1-1798708721/*EGfbK5a/agent/codex.txt'))
lines=log.read_text().splitlines()
header=next(base.glob('easy-pool/bme-253-*__round-1/environment/poly_utils.h'))
for i in [17,23,28,51,58,67,74,80,91,97,114,131,143,174,156,160,196,200]:
    d=json.loads(lines[i])['item']
    assert d['status']=='completed' and d['exit_code']==0
    cmd=shlex.split(d['command'])[-1]
    if i==17:
        s=header.read_text()
        start=s.index('    for (const auto &polytope : partition(n)) {',s.index('inline void fill_injection_matrix'))
        Path('poly_utils.h').write_text(s[:start]+cmd.split('\n',1)[1].split('\nEOF')[0]+'\n}\n}\n')
        continue
    for line in cmd.splitlines():
        if line.startswith("sed -i "):
            args=shlex.split(line)
            assert args[-1]=='estimate.py' and len(args)==4
            subprocess.run(args,check=True)
    if "<<'PY'" in cmd:
        code=cmd.split("<<'PY'\n")[1].split('\nPY\n')[0].split("cache = Path(")[0]
        if i==23:
            Path('estimate.py').write_text(code+'\n')
            continue
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.Call):
                assert (isinstance(node.func,ast.Name) and node.func.id in ('open','Path') and ast.unparse(node.args[0]) in ["'estimate.py'",'p']) or (isinstance(node.func,ast.Attribute) and node.func.attr in ['replace','index','read','write','read_text','write_text']),ast.unparse(node)
        exec(code,{})
