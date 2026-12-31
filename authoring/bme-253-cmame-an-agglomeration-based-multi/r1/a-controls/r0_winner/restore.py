"""Run from this directory. Restore selected source edits from the archived session."""
from pathlib import Path
import json,ast
base=Path('../../../..')
log=next(base.glob('synth/harbor-jobs/bme-sol-bme-253-cmame-an-agglome-r0-a1-1798699917/*/agent/sessions/*/*/*/*.jsonl'))
lines=log.read_text().splitlines()
header=next(base.glob('easy-pool/bme-253-*__round-0/environment/poly_utils.h'))
Path('poly_utils.h').write_bytes(header.read_bytes())
for idx in [35,46,125,200,243,269,316,333,356,409,426,443,476]:
    s=json.loads(lines[idx])['payload']['input'].split(chr(96))[1].replace(chr(92)*2,chr(92))
    if s.startswith('***'):
        file=Path(s.splitlines()[1].split()[-1])
        raw=file.read_text()
        for hunk in s.split('*** End Patch')[0].split('@@\n')[1:]:
            old,new=[''.join(l[1:] for l in hunk.splitlines(True) if not l.startswith(a)) for a in '+-']
            assert raw.count(old)==1,(idx,old)
            raw=raw.replace(old,new)
        file.write_text(raw)
    else:
        body=s.split("<<'PY'\n")[1].split('\nPY\n')[0]
        if idx==46:
            Path('estimate.py').write_text(body+'\n')
        else:
            for stmt in ast.parse(body).body:
                # Reapply only string edits and read/write of the target.
                assert isinstance(stmt,(ast.Assign,ast.Expr))
                for node in ast.walk(stmt):
                    if isinstance(node,ast.Call):
                        assert (isinstance(node.func,ast.Name) and node.func.id=='open' and ast.unparse(node.args[0])=='p') or (isinstance(node.func,ast.Attribute) and node.func.attr in ['replace','index','read','write'])
                exec(ast.unparse(stmt))
