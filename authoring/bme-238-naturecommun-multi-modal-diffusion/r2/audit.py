"""Recompute the published locks, archive comparison, control failures and runtime margins."""
from pathlib import Path
import hashlib,json,re,ast,math
r=Path(__file__).resolve().parent
a=r.parent
root=a.parents[1]
task=root/'tasks'/a.name
runs=('dev','dev_repeat','fresh','fresh_repeat')
controls=('r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop')
def read(name):
    folder=r/'results'/name
    d=json.loads((folder/'results.json').read_text())
    assert d['reward']==float((folder/'reward.txt').read_text())
    assert d['counts']['total']==34 and 'fatal' not in d['families']
    assert (d['reward']==1)==all(c['pass'] for c in d['cases'])
    return d
def wall(name):
    s=(r/'results'/name/'log').read_text()
    times=re.findall(r'real\s+(\d+)m([.0-9]+)s',s)
    assert len(times)==2
    return sum(int(m)*60+float(sec) for m,sec in times)
def rss(d):
    return next(c['metrics']['total_mib'] for c in d['cases'] if c['name']=='peak_rss_under_2048_mib')
def locks(d):
    for k,m in d['summary_metrics'].items():
        for agg in ('pooled','worst'):
            v=m[agg]
            lim=m[agg+'_ceiling']
            yield k,agg,v,lim,100*(1-v/lim)
def failures(d):
    return {reg:[k for k,m in d['summary_metrics'].items() if m['per_regime'][reg]>m['worst_ceiling']]
            for reg in d['summary_metrics']['shared']['per_regime']}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check():
    for base,manifest in [(a,'controls'),(task,'frozen')]:
        for line in (r/(manifest+'.sha256')).read_text().splitlines():
            digest,path=line.split()
            assert sha(base/path)==digest
    pub=[task/'instruction.md',task/'task.toml',*(task/'environment').iterdir()]
    assert len(pub)==8
    for p in pub:
        assert p.is_file() and not p.is_symlink()
        assert sha(p)+'  '+str(p.relative_to(task)) in (a/'PUBLIC-HANDOFF.md').read_text()
        assert not re.search(r'(?i)(doi\.org|arxiv|github|scdiffusion|bioRxiv|nature commun|shiqilong|hongyisen|spark-7873|/home/|/data/shared|modelscope|hf-mirror|https?://|3915302640|103652182)',p.read_text())
    defs=ast.parse((task/'tests/drift.py').read_text())
    regimes=ast.literal_eval(next(n.value for n in defs.body if isinstance(n,ast.Assign)))
    for p in (task/'tests').iterdir():
        s=p.read_text()
        if p.name=='cohorts.py':
            s=s.replace('BASE_SEED = 3915302640','BASE_SEED = '+(r/'fresh-seed').read_text().strip())
        assert (r/'fresh'/p.name).read_text()==s
    archived=next(root.glob('synth/harbor-jobs/*238*r1-a1-1798640592/*/verifier/results.json'))
    original=json.loads(archived.read_text())
    assert read('reproduction')['reward']==original['reward']==1
    assert read('reproduction')['summary_metrics']==original['summary_metrics']
    print('Original 34/34 and complete metric summary reproduced')
    assert read('dev')['panels']==read('dev_repeat')['panels']
    assert read('dev')['summary_metrics']==read('dev_repeat')['summary_metrics']
    assert read('fresh')['panels']==read('fresh_repeat')['panels']
    assert read('fresh')['summary_metrics']==read('fresh_repeat')['summary_metrics']
    assert read('fresh')['panels']!=read('dev')['panels']
    ablation=read("response_priority")
    assert ablation["reward"]==0 and {c["name"] for c in ablation["cases"] if not c["pass"]}=={"sensitivity_pooled","sensitivity_worst_regime"}
    for name in (*runs,*controls):
        d=read(name)
        print(name,d['reward'],d['counts'],wall(name))
        assert d['reward']==int(name in runs)
        assert d['families']['resource_budget']['fail']==0
        if name in ('nop','standalone_bypass'):
            assert d['families']['execution_jacobian']['fail']
            continue
        assert all(c['pass'] for c in d['cases'] if not c['name'].endswith(('_pooled','_worst_regime')))
        assert len(d['panels'])==12 and all(c['ok'] and c['completed']==80 for c in d['panels'].values())
        metrics=d['summary_metrics']
        assert len(metrics)==6
        for k,m in metrics.items():
            pairs={reg:sum(d['panels'][str(i)]['means'][k] for i in pair)/2 for reg,pair,*_ in regimes}
            assert pairs==m['per_regime']
            assert m['worst']==max(pairs.values())
            assert math.isclose(m['pooled'],sum(pairs.values())/6,abs_tol=1e-14,rel_tol=0)
            assert f"| {m['pooled_ceiling']} | {m['worst_ceiling']} |" in (task/'environment/CONTRACT.md').read_text()
        if name in runs:
            rooms=[v[-1] for v in locks(d)]+[100*(1-rss(d)/2048)]
            print('Headroom range',min(rooms),max(rooms),'Runtime factor',600/wall(name))
            assert min(rooms)>=15 and max(rooms)<=24 and wall(name)<=150
        else:
            print(failures(d))
            assert sum(bool(v) for v in failures(d).values())>=4
    print('Release audit passed')
if __name__=='__main__':check()
