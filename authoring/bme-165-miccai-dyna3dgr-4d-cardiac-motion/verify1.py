from pathlib import Path
import sys,json,hashlib
a=Path(__file__).resolve().parent
base=a/'runs/r1'
t=a.parents[1]/'tasks'/a.name
trial=Path(json.loads((a/'HARBOR-SOL62M-R0.json').read_text())['attempts'][1]['trial_dir'])
def read(run):
    p=base/run
    j=json.loads((p/'results.json').read_text())
    v={c["name"]:c for c in j["cases"]}
    assert float((p/'reward.txt').read_text()) == (run in ['original','dev1','dev2','fresh1','fresh2','concurrent_validation'])
    assert v["compile_and_import"]["pass"] and v["workspace_files_intact"]["pass"]
    if run in ['dev1','dev2','fresh1','fresh2','concurrent_validation']:
        src=t/'solution'
    elif run=='nop':
        src=t/'environment'
    else:
        src=a/'a-controls'/('r0_winner' if run=='original' else run)
    for line in (p/'sources').read_text().splitlines():
        digest,file=line.split()
        assert digest==hashlib.sha256((src/file).read_bytes()).hexdigest()
    return v,j['elapsed_sec']
def numeric(v):
    return {k:{key:x for key,x in c['details'].items() if key!='elapsed_sec'} for k,c in v.items()
            if c['family'] in ['accuracy','invariants'] or k in ('all_168_fitted_frames_forward_backward','determinism')}
def verify():
    old,_=read("original")
    for c in json.loads((trial/'verifier/results.json').read_text())['cases']:
        for k in ('metrics','pooled_mean'):
            if k in c['details']:assert old[c['name']]['details'][k]==c['details'][k]
    print('Round 0 replay equal including per-case metrics')
    for split in ['dev','fresh']:
        both=[]
        for n in [1,2]:
            run=split+str(n)
            v,time=read(run)
            assert time<=300 and v['determinism']['details']['max_diff']==0
            both.append(numeric(v))
            margins=[h for k in ['pooled','worst_regime'] for h in v[k]['details']['headroom_pct'].values()]
            print(run,time,min(margins),max(margins))
            assert min(margins)>=15 and max(margins)<=24
            for c in v.values():
                if c['family']=='accuracy':assert min(c['details']['headroom_pct'].values())>=15
        assert both[0]==both[1]
    if (base/'concurrent_validation').exists():
        stress,elapsed=read('concurrent_validation')
        assert numeric(stress)==numeric(read('fresh1')[0])
        print("additional concurrent validation timing",elapsed,1200/elapsed)
    for name in ['r0_winner','strong_competent_baseline','adaptive_joint','decoupled_or_static','standalone_bypass','nop']:
        v,time=read(name)
        failures=[sum(not x for x in c['details']['axis_pass'].values()) for k,c in v.items()
                  if c['family']=='accuracy' and k not in ('pooled','worst_regime')]
        print(name,time,failures)
        assert len(failures)==4 and not v['pooled']['pass']
        if name in ['strong_competent_baseline','r0_winner']:assert min(failures)>=2
        if name!='nop': assert v['all_168_fitted_frames_forward_backward']['pass'] and v['rotated_gaussian_probe_and_immutability']['pass']
        if name not in ('standalone_bypass','nop'):assert v['native_library_used_in_fit']['pass']
    assert (base/'r0_winner/sources').read_bytes()==(base/'original/sources').read_bytes()
if __name__=='__main__':verify()
