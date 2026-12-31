from pathlib import Path
import itertools, json, re, runpy, sys
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
old=runpy.run_path('before/tests/generator.py')
new=runpy.run_path(str(t/'tests/generator.py'))
extra=runpy.run_path('unseen_tests/generator.py')
assert old['LIMITS']==new['LIMITS']==extra['LIMITS']
assert old['REGIME_SEEDS']==new['REGIME_SEEDS']
contract=(t/'environment/CONTRACT.md').read_text()
for r in new['LIMITS']:
    rows=[[float(n.strip()) for n in row.strip('| ').split('|')] for row in re.findall(r'^\| '+r+r' \|([^\n]+)',contract,re.M)]
    assert rows==[list(new['LIMITS'][r].values()),new['COMBINED_LIMITS'][r]]
def strip_seeds(path):
    return re.sub(r'(?:REGIME|PREP)_SEEDS = {[^}]+}','SEEDS',path.read_text())
assert strip_seeds(t/'tests/generator.py')==strip_seeds(Path('unseen_tests/generator.py'))
for p in (t/'tests').rglob('*'):
    if p.is_file() and p.name!='generator.py':
        assert p.read_bytes()==(Path('unseen_tests')/p.relative_to(t/'tests')).read_bytes()
assert not any(p.is_symlink() for p in t.rglob('*'))
used=set()
for mode,src in zip(["dev","unseen"],[new,extra]):
    sizes=[]
    for r in src['REGIME_ORDER']:
        for pool,i in itertools.product(('REGIME_SEEDS','PREP_SEEDS'),range(19)):
            seed=src[pool][r]+i
            assert seed not in used
            used.add(seed)
            prep=i%3 if pool=='PREP_SEEDS' else None
            p=src['generate_panel'](r,seed,preparation=prep)
            if mode=='dev' and prep is None: assert old['generate_panel'](r,seed)==p
            reads=list(itertools.chain.from_iterable(p['batches']))
            assert len(p['batches'])==4 and 1<=len(p['whitelist'])<=128
            assert 1<=len(reads)<=12000 and len(reads)==len(p['truth'])
            assert sum(map(len,p['short_reads'].values()))<=12000
            for g,fr in p['short_reads'].items():
                assert len(fr)==len(p['fragment_starts'][g])
                assert all((b,u) in p['fragment_starts'][g] and n>0 and b in p['whitelist'] and re.fullmatch('[ACGT]{7}[ACG]{2}',u) for b,u,n in fr)
            assert all(len(s)==len(q)==240 and min(q)>=5 and max(q)<=23 and len(ex) in (2,3) and all(0<=l<h<=4096 for l,h in ex) for _,ex,s,q in reads)
            sizes.append((len(reads),p['truth'].count(None),len(set(p['truth']))-1))
    print(mode,'panels',len(sizes),'reads, recombinants, molecules',list(map(sum,zip(*sizes))),flush=True)
