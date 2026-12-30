"""Recheck frozen inputs, recovered winner parity and the entire score matrix."""
from pathlib import Path
import hashlib,json,re,sys
from limits import POOL,MAXIMUM

here=Path(__file__).resolve().parent
assert Path.cwd()==here
locked=here/'logs/locked'
study=here.parent.name
task=here.parents[2]/'tasks'/study
for line in (locked/'freeze.sha256').read_text().splitlines():
    digest,filename=line.split('  ')
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest,filename
table=re.findall(r'^\| [^|]+ \| ([0-9.]+) \| ([0-9.]+) \|$',(task/'environment/CONTRACT.md').read_text(),re.M)
assert [[float(x) for x in col] for col in zip(*table)]==[POOL,MAXIMUM]
replay=json.loads((here/'logs/replay.json').read_text())
job=here.parents[2]/'synth/harbor-jobs/bme-sol-bme-170-cvpr-tell2adapt--r0-a1-1798603904'
original=json.loads(next(job.glob('*/verifier/results.json')).read_text())
for k in ['counts','reward','regimes','pooled']:
    assert original[k]==replay[k],k
assert replay['reward']==1
print('Archived grader matched original, all regime and pooled values')
regimes=['slice_leakage','low_snr','band_loss','papillary_bias','regional_stunning','mixed']
def receipt(filename,expected):
    raw=(locked/filename).read_text()
    assert re.findall('^reward (.*)$',raw,re.M)==[str(float(expected))],filename
    if 'POOL ' not in raw:
        assert filename in ['nop','standalone_bypass'] and 'unimplemented entry point' in raw
        if filename=='standalone_bypass': assert 'standalone (30, 2) (30, 2, 72) True' in raw
        return {'reward':0.}
    lines={line.split()[0]:line.split()[1:] for line in raw.splitlines() if line}
    rows={k:list(map(float,lines[k][:5])) for k in regimes}
    failures={k:sum(y>lim for y,lim in zip(v,MAXIMUM)) for k,v in rows.items()}
    for k in regimes:
        if filename=='r0_winner':
            assert lines[k][5:]==["{'mass':","36}"],(k,lines[k])
        else: assert lines[k][5:]==['{}'],(k,lines[k])
    values=list(map(float,lines['POOL']+lines['MAX']))
    for col,avg,mx in zip(zip(*rows.values()),values[:5],values[5:]):
        assert abs(sum(col)/6-avg)<1e-13 and max(col)==mx
    headroom=[100*(1-y/z) for y,z in zip(values,POOL+MAXIMUM)]
    digest,_,elapsed,_,_,rss,_,_,cgroup=lines['digest']
    stats=dict(reward=float(expected),pooled=values[:5],worst=values[5:],regimes=rows,
               violations=failures,sha256=digest,elapsed=float(elapsed),rss=float(rss),
               cgroup=float(cgroup),mass_error=float(lines['max'][-2]))
    if expected:
        wall=float(lines['end_to_end'][0])
        stats.update(headroom=headroom,wall=wall)
        print(filename,wall,'s',round(600/wall,2),'x',*[round(x,2) for x in headroom])
        assert min(headroom)>=15 and max(headroom)<=24 and wall<=150
        assert max(float(cgroup),float(rss))<=3072 and stats['mass_error']<=.001
    else:
        print(filename,failures)
        assert min(headroom)<0
        if filename=='strong_competent_baseline':
            assert sum(x>=2 for x in failures.values())>=4
    return stats

if __name__=='__main__':
    paths=sys.argv[1:] or ['oracle-%s-%s'%(s,r) for s in ['17031',(locked/'seed').read_text().strip()] for r in (1,2)]+['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
    results={k:receipt(k,k.startswith('oracle-')) for k in paths}
    if not sys.argv[1:]:
        for k,a in results.items():
            if k.startswith('oracle-') and k.endswith('-1'):
                b=results[k[:-1]+'2']
                for key in ['sha256','regimes','mass_error']:
                    assert a[key]==b[key]
        (locked/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        print('All checks passed')
