from pathlib import Path
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
s=(here/'unstratified/workloads.py').read_text()
s=s.replace('84 deterministic','96 deterministic').replace('all 84 (','all 96 (').replace('14 scans each','16 scans each').replace('SCANS_PER_REGIME = 14','SCANS_PER_REGIME = 16')
s=s.replace('    rng = np.random.default_rng(seed)','''    # Block by protocol and receive array. The patient and acquisition
    # noise, including the transient states, use an independent stream.
    rng = np.random.default_rng(seed)
    slot = (seed-BASE-_REGIME_BASE_SEEDS[regime]) % SCANS_PER_REGIME
    protocol = np.random.default_rng(_REGIME_BASE_SEEDS[regime]+slot)
    def stratified(low,high,stride,offset):
        pos = (slot*stride+offset) % SCANS_PER_REGIME
        return low+(high-low)*(pos+rng.random())/SCANS_PER_REGIME''')
s=s.replace('mode = int(rng.integers(0, 3))','mode = slot % 3')
s=s.replace('    reference, moving = _make_coils(rng,','    reference, moving = _make_coils(protocol,')
s=s.replace('cov = _make_cov(rng,','cov = _make_cov(protocol,')
s=s.replace('rng.uniform(0.082, 0.098)','stratified(0.082, 0.098,5,1)').replace('rng.uniform(0.025, 0.033)','stratified(0.025, 0.033,9,3)')
import re
s=re.sub(r'te = float\(rng.uniform\(([^)]*)\)\)',r'te = stratified(\1,7,4)',s)
s=re.sub(r'sigma = float\(rng.uniform\(([^)]*)\)\)',r'sigma = stratified(\1,11,0)',s)
# Prescribed hardware gradient range and lobe burden, with patient variation.
i=s.index('    cx_b, cy_b')
j=s.index('    for l in range(L):',i)
s=s[:i]+s[i:j].replace('rng.', 'protocol.')+s[j:]
s=s.replace('        Fl = F_static + dF','        Fl = F_static + dF')
s=s.replace('    for l in range(L):\n        if regime == "Respiratory":','''    # Independently vary location, width and amplitude within a severity band.
    lobes = [(a+rng.uniform(-.025,.025), b+rng.uniform(-.025,.025),
              c*rng.uniform(.95,1.05), d*rng.uniform(.93,1.07)) for a,b,c,d in lobes]
    F_static += rng.normal()*x+rng.normal()*y
    for l in range(L):
        if regime == "Respiratory":''')
s=s.replace('rng.uniform(3.8, 6.2)','stratified(3.8,6.2,3,1)')
s=s.replace('rng.uniform(0.26, 0.305)','rng.uniform(0.267, 0.298)').replace('rng.uniform(0.30, 0.355)','rng.uniform(0.31, 0.345)')
s=s.replace('rng.uniform(1.00, 1.14)','rng.uniform(1.025, 1.115)')
s=s.replace('rng.uniform(0.80, 1.20)','rng.uniform(0.85, 1.15)')
(task/'tests/workloads.py').write_text(s)
s=(here/'unstratified/verify_suite.py').read_text().replace('84 scans','96 scans').replace('all_84','all_96').replace('== 84','== 96').replace('/84','/96')
(task/'tests/verify_suite.py').write_text(s)
