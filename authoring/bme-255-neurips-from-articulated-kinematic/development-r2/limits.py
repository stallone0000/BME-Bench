from pathlib import Path
from ast import literal_eval
import sys
p=Path('../../tasks')/Path.cwd().name
names=['Pooled','Transport','Closure','Queue','Combined']
rows=[literal_eval(l) for l in Path(sys.argv[1]).read_text().splitlines()]
assert len(rows)==len(names) and all(len(r)==5 for r in rows)
assert all(sum(v)/4>bound for v,bound in zip(zip(*rows[1:]),rows[0]))
ref=p/'tests/ref_ops.py'
s=ref.read_text()
head=s[:s.index('POOLED_CEILINGS = ')]
tail=s[s.index('\n\ndef verify_workspace_prefix'):]
ref.write_text(head+'POOLED_CEILINGS = np.array('+str(rows[0])+')\nREGIME_CEILINGS = np.array([\n'+''.join(f'    {r},  # {n}\n' for n,r in zip(names[1:],rows[1:]))+'])\n'+tail)
contract=p/'environment/CONTRACT.md'
s=contract.read_text().split('| Pooled |')[0]
s=s.replace('Every column must meet **both** ceilings below, with','Every column must satisfy the pooled ceiling and the corresponding\nceiling in each of the four regimes. Compare using float64 arithmetic with')
contract.write_text(s+''.join('| '+n+' | '+' | '.join(map(str,r))+' |\n' for n,r in zip(names,rows)))
