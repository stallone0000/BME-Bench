from pathlib import Path
from sys import argv
import textwrap
a=Path('a-controls')
s=Path(argv[1])
proto=Path('proto.py').read_text()
base=proto[:proto.index('def recover')].replace('from device import electrodes','')
base=base.replace('def factor(P):','def factor(P):\n    """Banded precision square root with both triangular solves."""')
jac=proto[proto.index('def jac'):proto.index('def best')].replace('    x=net.prepare','    # Freeze only the attention residual in this approximate curvature.\n    # Each local output then has just one input patch, so eight VJPs suffice.\n    x=net.prepare')
def write(file,body):
    file.write_text("""#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # Receiver extension/,$d' receiver.py
cat >> receiver.py <<'EXT'
    # Receiver extension
    def recover(self, case):
        return reconstruct(self, case)


"""+base+body+'\nEXT\n')
    file.chmod(0o755)
main='''def reconstruct(net,c):
    # Complete the square for raw measurements and source innovations.
    F,P,mean=physical(c)
    tau=float(c['tau'])
    d0=np.zeros(1400)
    # Start with soft side information. Rebuild the metric near each
    # improved estimate. Only the preconditioner drops cross-token terms.
    plan=[(.006,.18,30),(.002,.07,36),(.0007,.025,45),(tau,.009,69)]
    for tau,reg,n in plan:
'''+proto[proto.index('        e=torch.from_numpy((F@(mean+d0)'):]
main=main.replace('        def fun(z):','        # Evaluate the full coupled objective in whitened coordinates.\n        def fun(z):').replace('maxiter=n,','maxiter=n,maxfun=n+10,maxls=10,')
write(s/'solve.sh',jac+main)
baseline='''def reconstruct(net,c):
    # Exact posterior whitening of the AR + raw problem. Joint MAP
    # refinement uses the complete neural transfer, including attention.
    F,P,mean=physical(c)
    tau=float(c['tau'])
'''+proto[proto.index('    inv=factor(Q)'):proto.index('def jac')].replace('factor(Q)','factor(P)').replace('maxiter=its','maxiter=240,maxfun=240,maxls=15')
write(a/'strong_competent_baseline.sh',baseline)
write(a/'decoupled_or_static.sh','''def reconstruct(net,c):
    # Raw Gaussian smoother followed by one linear matched-filter correction
    # on missing contacts, then reproject through the same physical array.
    F,P,mean=physical(c)
    est=torch.tensor((F@mean).reshape(16,200))
    residual=c['link']-net.telemetry(est,c)
    use=(~c['blank'] & ~c['keep'] & ~c['pad'][:,None]).repeat_interleave(20,1)
    corr=(residual@c['bank']).reshape(16,200)
    H=sparse.diags(use.numpy().ravel().astype(float))@F
    weight=1/.012**2
    change=sparse.linalg.spsolve(P+weight*(H.T@H),weight*(H.T@corr.numpy().ravel()))
    return torch.from_numpy((mean+change).reshape(200,7))
''')
(a/'nop.sh').write_text('#!/bin/bash\ntrue\n')
(a/'standalone_bypass.sh').write_text("""#!/bin/bash
set -eu
cat > /workspace/standalone.py <<'PYTHON'
"""+base+'''def recover(case):
    return torch.tensor(physical(case)[2].reshape(200,7))
PYTHON
''')
for p in a.glob('*.sh'):p.chmod(0o755)
