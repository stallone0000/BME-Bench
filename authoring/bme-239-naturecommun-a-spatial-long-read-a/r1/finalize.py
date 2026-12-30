from pathlib import Path
import runpy
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('One panel is a batch','One panel is a stream')
s=s.replace('before grouping the current batch.', 'before grouping the current batch.').replace('whitelisted tag string, valid original-format UMI string','whitelisted tag string, valid original-format UMI string').replace('Keys must be distinct.', 'Keys must be distinct two-tuples of built-in Python strings.')
s=s[:s.index('| wash |')]+''.join('| '+k+' | '+' | '.join(map(str,v.values()))+' |\n' for k,v in runpy.run_path('tests/metrics.py')['LIMITS'].items())+s[s.index('\nPassing all checks'):]
p.write_text(s)
