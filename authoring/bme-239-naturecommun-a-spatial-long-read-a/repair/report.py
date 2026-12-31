from pathlib import Path
import ast,json,re,sys,subprocess
from statistics import mean
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
def data(d):
    return json.loads((Path(d)/'results.json').read_text())
def reward(d):
    return float((Path(d)/'reward.txt').read_text())
def digest(run):
    return next(c['detail'].split()[-1] for c in run['cases'] if c['name']=='additional_batches_valid')
def margin(row):
    return 100*(1-row['value']/row['limit'])
def binding(metrics):
    return {k:min(margin(row[k]) for row in metrics.values()) for k in metrics['combined_pooled']}
def summary(row):
    return [f"{v['value']:.6f}" for v in row.values()]
def pct(values):
    return [f'{x:.2f}%' for x in values]
def table(rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [rows[0],['---']*len(rows[0])]+rows[1:])
def save(name,d):
    Path(name).write_text(json.dumps(d,indent=2)+'\n')
def harbor(name,expected):
    job=Path('harbor')/('sql-239-'+name)
    trial,=job.glob('*/result.json')
    assert json.loads(trial.read_text())['exception_info'] is None
    v=trial.parent/'verifier'
    assert reward(v)==expected
    return data(v)
def read_seeds(d):
    tests=Path(d+'_tests')
    s=(tests/'generator.py').read_text()
    def slim(x):
        return re.sub(r'(?:REGIME|PREP)_SEEDS = {[^}]+}','SEEDS',x)
    assert slim(s)==slim((t/'tests/generator.py').read_text())
    for p in (t/'tests').rglob('*'):
        if p.is_file() and p.name!='generator.py':
            assert p.read_bytes()==(tests/p.relative_to(t/'tests')).read_bytes()
    return [ast.literal_eval(re.search(k+' = ({[^}]+})',s)[1]) for k in ('REGIME_SEEDS','PREP_SEEDS')]
runs=['dev','unseen']
records={r:data(r) for r in runs}
cols=['Spatial','Family','Phantom','Lost rep','Escape']
runtime=[['Docker pair','Checks per run','Seconds','Worker peak MiB','Reward']]
details={}
for r,entry in records.items():
    twin=data(r+'2')
    assert reward(r)==reward(r+'2')==1
    assert entry['metrics']==twin['metrics'] and digest(entry)==digest(twin)
    assert entry['counts']==twin['counts']==dict(total=122,**{'pass':122},fail=0)
    seconds=[entry['elapsed_sec'],twin['elapsed_sec']]
    assert max(seconds)<=120
    rss=[round(int((Path(x)/'log').read_text().split()[-1])/1024,2) for x in [r,r+'2']]
    runtime.append([r,'122/122',' / '.join(map(str,seconds)),max(rss),'1.0 × 2'])
    details[r]=dict(reward=1.,times_sec=seconds,peak_worker_mib=max(rss),commitment_sha256=digest(entry),
                   binding_headroom_pct={k:round(v,4) for k,v in binding(entry['metrics']).items()})
    if r!='dev':details[r]['seeds']=read_seeds(r)
base=records['dev']['metrics']
avg={s:{k:dict(limit=v['limit'],value=mean(records[r]['metrics'][s][k]['value'] for r in runs[1:])) for k,v in row.items()} for s,row in base.items()}
first=harbor('original-oracle',1)
assert first['metrics']=={k:base[k] for k in first['metrics']}
native=harbor('release-oracle',1)
assert digest(native)==digest(records['dev']) and native['metrics']==base
baseline=harbor('release-nop',0)
assert baseline['metrics']==data('final/nop')['metrics']
hrows=[['Harbor 0.28.0','Passed','Seconds','Reward']]
for name,d,r in [('Original oracle',first,1),('Original nop',harbor('frozen-nop',0),0),('Release oracle',native,1),('Release nop',baseline,0)]:
    hrows.append([name,f"{d['counts']['pass']}/{d['counts']['total']}",d['elapsed_sec'],f'{r}.0'])
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_classical']
crows=[['Control','Passed','Seconds','Reward',*cols]]
for c in controls:
    d=data('final/'+c)
    assert reward('final/'+c)==0
    crows.append([c,f"{d['counts']['pass']}/{d['counts']['total']}",d['elapsed_sec'],'0.0',*(summary(d['metrics']['combined_pooled']) if d['metrics'] else ['—']*5)])
strong=data('final/strong_competent_baseline')['metrics']
regimes=['wash','burst','crowd','reload']
srows=[['Combined schedule',*cols]]
for r in regimes:
    row=strong['combined_'+r]
    assert sum(not x['passed'] for x in row.values())>=2
    srows.append([r,*[f"{x['value']:.6f} "+('pass' if x['passed'] else 'fail') for x in row.values()]])
mrows=[['Scope',*cols]]
brows=[['Tightest per loss',*cols]]
for r,m in [(r,e['metrics']) for r,e in records.items()]:
    mrows.append([r,*pct(map(margin,m['combined_pooled'].values()))])
    brows.append([r,*pct(binding(m).values())])
metrics=[['Scope','Loss','Limit',*runs]]
for s,row in base.items():
    for k,v in row.items():
        values=[e['metrics'][s][k] for e in records.values()]
        metrics.append([s,k,repr(v['limit']),*[f"{x['value']:.6f} ({margin(x):.2f}%)" for x in values]])
matrix=[['Combined loss',*cols],['Limit',*[repr(v['limit']) for v in base['combined_pooled'].values()]]]
for r,e in records.items():
    matrix.append([r,*summary(e['metrics']['combined_pooled'])])

old=json.load(open('before/A-STATUS.json'))
status={k:old[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms')}
status.update(status='ready_for_b',round=2,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
  controls={c:0. for c in controls},resolved_defects=['SOLUTION_OVERFIT_UMI_OVERMERGE','SOLUTION_HARDCODED_FRAGMENT_SIGMA'],
  harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=native['elapsed_sec'],total_hidden_cases=122,
  scored_panels=152,oracle=details,unseen_binding_headroom_pct={k:round(v,4) for k,v in binding(avg).items()})
status['unseen_pooled_headroom_pct']={k:round(margin(v),4) for k,v in avg['combined_pooled'].items()}
status['original_harbor_oracle_reward']=1.
status['original_harbor_nop_reward']=0.
status['oracle_repeats_per_suite']=2
status['unseen_suites']=1
status['freeze_sha256']=__import__('hashlib').sha256(Path('freeze.sha256').read_bytes()).hexdigest()
status['headroom_definition']='Minimum margin over the 22 checks per loss on the final frozen independent suite. Individual margins appear in A-REPORT.md.'
save('pending.json',status)
Path('tables.md').write_text('\n\n'.join([table(runtime),table(hrows),'## Control discrimination',table(crows),table(srows),'## Combined losses and headroom',table(matrix),table(mrows),table(brows),'## All continuous checks','Each cell shows loss and headroom. Values in results.json are unrounded.',table(metrics)])+'\n')
print(table(brows),table(mrows),sep='\n')
