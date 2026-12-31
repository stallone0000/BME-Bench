from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
limits = [
    [0.337, 0.0203, 0.641, 0.171, 0.374, 0.0296],
    [0.296, 0.0175, 0.600, 0.136, 0.323, 0.0249],
    [0.412, 0.0255, 0.670, 0.230, 0.451, 0.0460],
    [0.327, 0.0222, 0.758, 0.172, 0.364, 0.0291],
    [0.315, 0.0180, 0.582, 0.152, 0.339, 0.0234],
    [0.384, 0.0198, 0.694, 0.191, 0.445, 0.0288],
]
p=t/'tests/run_verifier.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS =')]+'LIMITS = [\n'+''.join('    '+repr(x)+',\n' for x in limits)+']\n'+s[s.index('CONFORMANCE_TOL'):])
p=t/'environment/CONTRACT.md'
s=p.read_text().split('| Pooled |')[0]
s=s.replace('The intact backup is `m(complete)', 'The intact backup is `m(X)').replace('They affect at most 5% in probability per entry', 'The probability of an impulse is at most 5% per entry')
names=['Pooled','Posterior alpha','Bilateral burst','Staggered spindles','Migrating multiband','Chain surge']
for name,row in zip(names,limits):
 s+='| '+name+' | '+' | '.join(f'{v:.4f}' for v in row)+' |\n'
p.write_text(s)
