from pathlib import Path
import hashlib
t=Path.cwd().parents[2]/'tasks'/Path.cwd().parent.name
s=Path('frozen.md').read_text()
s=s.replace('alongside the supplied geometry and worker adapter.', 'alongside the supplied geometry, worker adapter and read-only copies of sampler.py, models.py, path.py and prior.npy. These modules are importable by name. The prior weights are resolved relative to sampler.py.').replace('The fixed prior runs separately.', 'The controller runs its own isolated copy of the fixed prior.').replace('It must operate on its arguments alone.', 'Use only the supplied inputs, modules, weights and within-examination state.').replace('The two instances may share past observations within an examination.', 'Both instances run in the same interpreter. They may share past observations and derived estimates within an examination.').replace('All pixel columns are retained.', 'All pixel columns are retained. The supplied CSR coefficients are authoritative, including for corner and grazing intersections.').replace('The verifier owns the sampler. You can call it locally for experiments from the workspace.', 'Local sampler calls are optional and count toward the same resource limits. They have no effect on the controller’s independent calls. Each call uses the fixed stage time, 8×8 patches at stride four, four pixels of zero padding on all sides, and a uniform mean over the four predictions at each pixel. The shipped implementation defines the exact arithmetic.').replace('There are four acquisition regimes with three examinations each.', 'The 12 distinct examination conditions are grouped into four acquisition regimes of three examinations each.').replace('All comparisons include equality.', 'All comparisons include equality. Scores use unrounded values. Tied maxima have the same effect regardless of examination order.')
s=s.replace("They can use each other,", "The editable modules can import each other,")
g=Path('frozen/grade.py').read_text().replace("['geometry.py','worker.py','leapCT.py','detector.py']", """['geometry.py','worker.py','sampler.py','models.py','path.py','prior.npy',
                 'leapCT.py','detector.py']""")
for old,new in [
('0.00170','0.00100'),('0.00180','0.00109'),
('0.00090','0.000326'),('0.001092','0.000358'),
('0.000855','0.000729'),('0.000934','0.00081'),
('0.00174','0.00141'),('0.002023','0.001785'),
('0.01065','0.00814'),('0.0119','0.00893')]:
    assert s.count(old)==1 and g.count(old[1:])==1
    assert float(new)<=float(old)
    s=s.replace(old,new)
    g=g.replace(old[1:],new[1:])
(t/'environment/CONTRACT.md').write_text(s)
(t/'tests/grade.py').write_text(g)
fixed=t/'tests/fixed.sha256'
fixed.write_text(''.join(hashlib.sha256((t/'environment'/name).read_bytes()).hexdigest()+'  '+name+'\n' for _,name in (line.split() for line in fixed.read_text().splitlines())))
