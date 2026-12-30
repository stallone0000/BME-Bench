"""Resample all hidden return draws without disturbing the starting families."""
from pathlib import Path
import sys
p=Path('/tmp/stress/workloads.py')
s=p.read_text()
marker='    return families\n'
assert s.count(marker)==1
p.write_text(s.replace(marker, '''
    draws=random.Random('''+str(int(sys.argv[1]))+'''+65537*'ABCD'.index(name))
    for f in families:
        f['phase_rng']=random.Random(draws.getrandbits(64))
        for i,s in enumerate(f['sites']):
            origin=f['Z'][i]
            shared=(f['sm'],f['sf'])[origin]
            carriers=[origin==0,origin==1,shared]
            f['followup_draws'][i]=[
                _sample_binom(draws,12,s['bias'] if carrier and not f['D'][i] else s['error'])
                for carrier in carriers]
    return families
'''))
