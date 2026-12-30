from pathlib import Path
from textwrap import indent
d = Path('a-controls')
t = Path('../../tasks')/Path.cwd().name
def wrap(code):
    return '''#!/bin/bash
set -eu
cd /workspace
python3 - <<'INSTALL'
from pathlib import Path
p = Path('layers.py')
s = p.read_text()
a = s.index('        # BEGIN COMPILER\\n') + len('        # BEGIN COMPILER\\n')
b = s.index('        # END COMPILER\\n', a)
p.write_text(s[:a] + r"""\n''' + indent(code.strip(), ' '*8) + '''\n""" + s[b:])
INSTALL
'''
def save(p,s):
    p.write_text(s)
    p.chmod(0o755)
core=Path('core.py').read_text().split('    def fit')[0]+'''    return att, f, x0, energy
'''
sol=Path('oracle8.py').read_text().replace('energy, fit = problem','energy = problem')
sol=sol.replace('    n = len(f)\n','')
sol=sol[:sol.index('    best = None')]+''.join(line[4:] for line in sol[sol.index('        ids = torch.tensor'):sol.index('        val = energy(ids,bias)')].replace('diag.pow(exponent)','diag.pow(.85)').splitlines(True))+'''    return ids, bias

'''+sol[sol.index('def refine'):]
sol=sol.replace("    return ids, bias","    return ids, conserve(ids,bias,energy)")+"\n"+Path('project').read_text()
save(t/'solution/solve.sh' ,wrap(core+sol+'\nreturn compile_cache(panel)'))
save(d/'nop.sh','#!/bin/bash\nset -eu\ntrue\n')
save(d/'standalone_bypass.sh','''#!/bin/bash
set -eu
cat >/workspace/cache.py <<'PY'
import torch
def plan(panel):
    n = panel.tokens.size(1)
    ids = torch.linspace(0,n-1,panel.capacity).round().long()
    return ids, torch.zeros(2,3,len(ids),dtype=torch.float64)
PY
''')
save(d/'decoupled_or_static.sh',wrap('''
out = panel.model(panel.tokens)
w = out["attention_map_1"].sum((0,1,2))
w[0] = torch.inf
ids = w.topk(panel.capacity).indices.sort().values
return ids, w.new_zeros(2,3,len(ids))
'''))
strong=Path('strong.py').read_text().replace('energy, fit = problem','energy = problem').replace('1.8*f','4*f').replace('bias = fit(ids, initial-initial.mean(-1,keepdim=True), 65)','bias = fit(ids, initial-initial.mean(-1,keepdim=True), .0002, 40)').replace('val = energy(ids,bias).item()', 'val = energy(ids,bias,.0002).item()').replace('    return best[1:]','''    _, ids, bias = best
    for scale, steps in [(.01,45), (.5,55), (20.,65), (3000.,90), (1.e7,100), (1.e12,140)]:
        bias = fit(ids,bias,scale,steps)
    return ids,bias''')
strong=strong.replace('    n = len(f)','''    def fit(ids, initial, scale, steps):
        b = initial.clone().requires_grad_()
        opt = torch.optim.LBFGS([b], max_iter=steps, history_size=24,
            line_search_fn='strong_wolfe', tolerance_change=1.e-12)
        def closure():
            opt.zero_grad()
            loss = energy(ids, b.clamp(-5,5), scale)
            loss.backward()
            return loss
        opt.step(closure)
        return b.detach().clamp(-5,5)
''')
save(d/'strong_competent_baseline.sh',wrap(core.replace('.1**2','.122**2').replace('.08**2','.082**2',1).replace('.055**2','.047**2').replace('.08**2','.074**2')+strong+'\nreturn compile_cache(panel)'))
