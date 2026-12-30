from pathlib import Path
import subprocess,sys
p=Path('../../../../tasks')/Path.cwd().parents[1].name/'tests/grade.py'
sys.argv.append('/unused')
exec(p.read_text().split('\nevaluate()')[0])
for raw,fit in [(b'1',True),(b'nan '*10,True),(b'9 '*10,True),(b'0.64 1.1',False),(b'1 1.46',False),(b'1 1.2 '+b' '*2097152,False),(b'garbage '*10,True)]:
    execute=lambda *a:raw
    try:
        invoke('text',10 if fit else 2,fit)
    except ValueError as e:
        print('Rejected',str(e)[:50])
    else: raise AssertionError
