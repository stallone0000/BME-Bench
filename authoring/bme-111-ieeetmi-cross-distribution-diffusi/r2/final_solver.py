from pathlib import Path
t=Path.cwd().parents[2]/'tasks'/Path.cwd().parent.name
p=t/'solution/recover.py'
s=Path('sparse/recover.py').read_text().replace('    h = float','    locked = ~valid.any(2)\n    h = float').replace('    if follow:\n        x0 = CTReconstructor.baseline\n        if stage == 0:\n            x = x0\n    elif stage == 0:', '    if not follow and stage == 0:').replace('    z = invert(x,h) if stage == 0 else self.material','''    if stage:
        z = self.material
    elif follow:
        z = CTReconstructor.material0
    else:
        z = invert(x,h)''').replace('            CTReconstructor.baseline = out.copy()\n','').replace('        det.b = v[l:]/.38','        det.d[locked] = enc[locked]\n        det.b = v[l:]/.38').replace('        return cost, np.concatenate','        gd[locked] = 0.\n        return cost, np.concatenate').replace('    det.d[~valid.any(2)] = enc[~valid.any(2)]\n','').replace('    if not follow and stage == 0:', '''    if not follow and stage == 0:
        CTReconstructor.material0 = None''').replace('    support = mask if stage < 2 else z > .16','    support = mask if stage < 2 else mask & (z > .16)')
s=s.replace('    target = x.copy()', '    target = x.copy()').replace('            delta = f-CTReconstructor.material0','            # Shrink changes before blurring to keep small enhancements localized.\n            delta = f-CTReconstructor.material0')
p.write_text(s)
