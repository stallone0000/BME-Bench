from pathlib import Path
import shutil
c=Path('a-controls')
sol=Path('../../tasks')/Path.cwd().name/'solution'
for name in ['strong_competent_baseline','standalone_bypass','decoupled_or_static']:
    shutil.copytree(sol,c/name,dirs_exist_ok=True)
s=(sol/'inverse.py').read_text()
strong=s[:s.index('    # Marginalize')] + '''    # Fix acquisition gains at marginal ML and optimize missing samples
    # jointly with packet calibration under the conditioned full source model.
    def normal(v):
        return v + adj(precision(synth(v)))

''' + s[s.index('    def cg'):s.index('    # Schur')] + '''    def post(g):
        g = project(g)
        return project(synth(cg(adj(g), 42))) + var * g

    data = base.flatten(1)
    center = complete(synth(cg(adj(precision(data)), 480)), data)

''' +s[s.index('    def code'):]
(c/'strong_competent_baseline/inverse.py').write_text(strong)
decoupled=s[:s.index('    # Schur')]+s[s.index('    anchor ='):s.index('    # Keep the precision')]+'''    x = center
'''+s[s.index('    # Restore exact'):]
(c/'decoupled_or_static/inverse.py').write_text(decoupled)
p=c/'standalone_bypass/solve.sh'
p.write_text(p.read_text().replace('recover(self, raw','recover(calibrated(), raw'))
(c/'nop/solve.sh').write_text('#!/bin/bash\nexit 0\n')
(c/'nop/solve.sh').chmod(0o775)
