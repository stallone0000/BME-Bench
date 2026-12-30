from pathlib import Path
import shutil
a = Path(__file__).parent
src = a.parents[1]/"tasks"/a.name/"solution"
ctrl = a/"a-controls"
for name in ['two_step','strong_competent_baseline','decoupled_or_static','standalone_bypass','instant_reports','endpoints']:
    d = ctrl/name
    d.mkdir(exist_ok=True)
    shutil.copy2(src/'solve.sh',d/'install.sh')
    shutil.copy2(src/'study.py',d/'study.py')
    code = (src/'exam.py').read_text()
    if name == 'two_step':
        code = code.replace('depth = 4','depth = 2')
    if name == 'strong_competent_baseline':
        code = code.replace('mapping = np.eye(12)','mapping = np.tile(np.eye(4),(1,3))/3')
    if name == 'decoupled_or_static':
        code = code.replace('self.edges.append((parent,slot,legal))','''# Fix the order before the first observation. Scan the fastest
            # initial slot first, finish that plane, then repeat for the other.
            latency = x['seconds'][0,0].mean(-1) + x['lag']
            first = int(latency.argmin())
            other = 2 - 2*(first//2)
            third = other + int(latency[other:other+2].argmin())
            plan = [first, first^1, third, third^1]
            self.edges.append((parent,slot,legal & (slot==plan[d])))''')
    if name == 'instant_reports':
        code = code.replace('self.groups.append(ids.ravel())','self.groups.append(np.arange(len(ids)))')
    if name == 'endpoints':
        code = code[:code.index('    p = diff.transpose')] + '    return (diff[:,[0,-1]]<=0).all((1,2))\n'
    if name == 'standalone_bypass':
        shutil.copy2(a/'b-controls/standalone_bypass/study.py',d/'study.py')
    (d/'exam.py').write_text(code)

# Same full horizon rollout and fractional master, but each dispatch prices
# at most two more attempts with terminal adjudication at the moving cutoff.
d = ctrl/'rolling_two'
d.mkdir(exist_ok=True)
shutil.copy2(src/'solve.sh',d/'install.sh')
shutil.copy2(src/'study.py',d/'study.py')
code = (src/'exam.py').read_text()
start = code.index("            value = np.minimum")
end = code.index("            live = np.zeros",start)
inner = code[code.index('                ids = self.groups[d]'):end].replace('                act[sl] = np.where(chosen,chosen,act[sl])','                if d == now:\n                    act[sl] = np.where(chosen,chosen,act[sl])')
from textwrap import indent
code = code[:start]+'''            for now in range(depth):
                value = np.minimum(a,r)
                for d in reversed(range(now,min(now+2,depth))):
'''+indent(inner,'    ')+code[end:]
(d/'exam.py').write_text(code)
