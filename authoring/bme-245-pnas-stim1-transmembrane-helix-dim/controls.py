"""Refresh the two matched controls with the current physical basis."""
from pathlib import Path
a = Path(__file__).resolve().parent
solution = a.parents[1]/'tasks'/a.name/'solution'
s = (solution/'rcmodel.py').read_text()
for name in ['strong_competent_baseline','decoupled_or_static']:
    folder = a/'a-controls'/name
    old = (a/'r1'/name/'rcmodel.py').read_text()
    if name == 'strong_competent_baseline':
        start = old.index('    # Quasi-Poisson')
        stop = old.index('    return coef')
        quasi = old[start:stop].replace('(coef-target)*ridge', 'coef*ridge')
        quasi = '    design = np.vstack([A,A])\n    design[len(i):,:k] *= -1\n' + quasi
        model = s[:s.index('    energy = A')] + s[s.index('    y = np.r_'):s.index('    # Marginalize')] + quasi + s[s.index('    return coef'):]
    else:
        model = s[:s.index('        beta = center.copy()')] + old[old.index('        # Independent smooth'):]
    (folder/'rcmodel.py').write_text(model)
    (folder/'selector.py').write_bytes((solution/'selector.py').read_bytes())
