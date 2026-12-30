from pathlib import Path
import json
i=json.loads(Path('seed_spec.json').read_text())['task_id']
t=Path('../../tasks')/i
path=t/'environment/CONTRACT.md'
base=path.read_text().split('## Repeated events')[0].split('The same event must also')[0]
base=base.replace('The verifier calls both modules directly and through the wrapper.', 'The verifier calls both modules directly and through the wrapper. Direct and wrapped F for identical inputs must agree within 1e−12 absolute per entry. Return tuples in the given order.').replace('Use at most two CPU threads','Use at most two CPU threads (including a maximum of two configured threads per BLAS or OpenMP pool)').replace('meet the','meet the')
limits=json.loads(Path('r2/limits.json').read_text())
rows=['| '+label+' | '+' | '.join(map(str,row))+' |' for label,row in zip(['(6,6) | 16','(7,5) | 15','(4,8) | 15','(6,7) | 18','Pooled | all'],limits)]
path.write_text(base+Path('r2/contract').read_text().replace('LIMITS','\n'.join(rows)))
