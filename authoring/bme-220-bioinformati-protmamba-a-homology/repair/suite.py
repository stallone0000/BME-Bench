"""Build a private stress fixture module for the regular verifier."""
import sys
from pathlib import Path
import secrets

root = Path(__file__).resolve().parents[1]
src = root.parents[1]/'tasks'/root.name/'tests'
dest = root/'repair'/sys.argv[1]
dest.mkdir(exist_ok=True)
seedfile = dest/'seed'
if not seedfile.exists():
    seedfile.write_text(str(secrets.randbits(60))+'\n')
seed = int(seedfile.read_text())
old = (root/'holdback/verify.py').read_text()
profiles = old[old.index('# median length'):old.index('def reference(')]
new = (src/'verify.py').read_text()
new = new.replace('m_out = dict(m)', 'm_out = dict(m, digest=hashlib.sha256(blob).hexdigest())')
fixtures = '''
def generate_scored_families():
    # Independent clade/indel generator, resample windows after gapping.
    families = []
    rates = [.103,.121,.136,.091,.112,.138,.078,.124,.110,.134,.081,.115]
    names = ("compact", "divergent", "two_clades", "single_span", "deletions",
             "long_repeat", "short_mixed", "insertions", "rare", "mosaic",
             "low_complexity", "variable_length")
    for k,profile in enumerate(PROFILES):
        rows, _, key = family(SEED,k,profile)
        rng = np.random.default_rng([SEED,41,k])
        spans = []
        for j,row in enumerate(rows):
            n = len(row.replace('-',''))
            if j%7 == 2:
                spans.append([])
                continue
            count = int(rng.integers(1,profile[7]+1))
            size = int(round((n+2*count+2)*rates[k]*7/6*rng.uniform(.72,1.28)))
            size = max(count, min(size, n))
            weights = rng.dirichlet(np.ones(count))
            widths = 1+rng.multinomial(size-count,weights)
            gaps = rng.multinomial(n-size,rng.dirichlet(np.ones(count+1)))
            if j%5 == 0:
                gaps[-1] += gaps[0]
                gaps[0] = 0
            elif j%5 == 1:
                gaps[0] += gaps[-1]
                gaps[-1] = 0
            regions = []
            pos = 0
            for gap,width in zip(gaps,widths):
                pos += int(gap)
                regions.append((pos,pos+int(width)))
                pos += int(width)
            spans.append(regions)
        length = _packed_len(rows,spans)
        density = sum(b-a for sp in spans for a,b in sp)/length
        assert 7000 <= length <= 16384 and .06 <= density <= .15
        families.append(dict(id=f'F{k+1:02d}_{names[k]}',regime=names[k],rows=rows,spans=spans,key=key))
    return families

'''
(dest/'verify.py').write_text(new[:new.index("def generate_scored_families")] +
    f'SEED = {seed}\n'+profiles+fixtures+new[new.index("def check_frozen_integrity"):])
(dest/'test.sh').write_bytes((src/'test.sh').read_bytes())
