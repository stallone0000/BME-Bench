"""Check both frozen panels and controls independently of the Docker verifier."""
import ast, hashlib, json, math, re, statistics, subprocess
from pathlib import Path

base = Path(__file__).resolve().parent
task = base.parents[1]/'tasks'/base.name
out = base/'runs/r2'
oracle = ['dev1','dev2','fresh1','fresh2']
controls = ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
source = (task/'tests/workloads.py').read_text()
ceilings = ast.literal_eval(source.split('CEILINGS = ',1)[1].split('\n\n',1)[0])
axes = list(ceilings['Pooled'])
regimes = [k for k in ceilings if k!='Pooled']
confirmatory={'timing-confirm':63617429,'timing-81247531':81247531,
              'timing-21894637':21894637,'timing-55906132':55906132}
panel_size = int(re.search('SUBJECTS_PER_REGIME = (\\d+)',(task/'tests/run_verifier.py').read_text())[1])


def receipt(name):
    return json.loads((out/name/'results.json').read_text())


def wall(name):
    return int(re.search(r'elapsed_ns (\d+)',(out/name/'run.log').read_text())[1])/1.e9


def headrooms(name):
    m = receipt(name)['metrics']
    return {(r,k):100*(1-m[r][k]/ceilings[r][k]) for r in ceilings for k in axes}


def aggregate_validation():
    # Give every subject in a regime equal weight across independent runs.
    metrics=[receipt(n)['metrics'] for n in confirmatory]
    means={r:{k:statistics.mean(s["means"][k] for m in metrics for s in m["subjects"] if s["regime"]==r)
              for k in axes} for r in regimes}
    means['Pooled']={k:statistics.mean(means[r][k] for r in regimes) for k in axes}
    for r in means:
        for k in axes:
            assert math.isclose(means[r][k],statistics.mean(m[r][k] for m in metrics),rel_tol=1.e-13)
    return means,{(r,k):100*(1-means[r][k]/ceilings[r][k]) for r in ceilings for k in axes}


def main():
    subprocess.run(['sha256sum','--quiet','-c',out/'frozen.sha256'],cwd=task,check=True)
    subprocess.run(['sha256sum','--quiet','-c',out/'controls.sha256'],cwd=base,check=True)
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=base/'a-controls/r1_winner',check=True)
    assert 'Reproduced all Round 1' in (out/'recovery/evidence.log').read_text()
    assert receipt('recovery')['reward']==1.
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base/'upstream-repo',text=True).strip()=='dd0a476d490a1ae3dbfd346e9ce57820014ff907'
    for src,dst in [('vae/vae_model.py','vae/vae_model.py'),('utils/simulator_trainer.py','utils/frontal.py')]:
        upstream,current=[{n.name:ast.dump(n) for n in ast.parse(p.read_text()).body if hasattr(n,'name')}
                          for p in (base/'upstream-repo'/src,task/'environment'/dst)]
        assert current and all(upstream[k]==v for k,v in current.items())
    handoff = (base/'PUBLIC-HANDOFF.md').read_text()
    public = [task/'instruction.md',task/'task.toml']+[p for p in (task/'environment').rglob('*') if p.is_file()]
    for p in public:
        assert f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}' in handoff
    doc=(task/'environment/CONTRACT.md').read_text()
    assert f'{panel_size} distinct subjects' in doc
    for r in ceilings:
        assert '| '+' | '.join([r]+[str(ceilings[r][k]) for k in axes])+' |' in doc
    assert all(ceilings['Pooled'][k]<statistics.mean(ceilings[r][k] for r in regimes) for k in axes)
    for name in oracle+controls:
        d=receipt(name)
        assert (out/name/'inputs.log').read_text().count(': OK')>=19
        assert d['reward']==float((out/name/'reward.txt').read_text())==float(name in oracle)
        assert d['counts']['total']==36 and d['resources']['total_peak_rss_mib']<=3072
        assert wall(name)<1200
        if name.startswith('fresh'):
            assert (out/name/'workloads.py').read_text()==re.sub('BASE_SEED = [0-9]+','BASE_SEED = 73149286',source)
        m=d['metrics']
        sub=m['subjects']
        assert sorted((x['regime'],x['index']) for x in sub)==sorted((r,i) for r in regimes for i in range(panel_size))
        if name in ('standalone_bypass','nop'):
            assert not d['cases'][2]['passed']
            assert ('decoder hook failed' if name=='standalone_bypass' else 'loss scalar mismatch') in d['cases'][2]['detail']
            continue
        assert all(c['passed'] for c in d['cases'][:6]),d['cases'][:6]
        for r in regimes:
            for k in axes:
                value = statistics.mean(x['means'][k] for x in sub if x['regime']==r)
                assert math.isclose(value,m[r][k],rel_tol=1.e-13)
            assert all(m[r][k]<=ceilings[r][k] for k in axes)==(name in oracle)
        for k in axes:
            assert math.isclose(statistics.mean(m[r][k] for r in regimes),m['Pooled'][k],rel_tol=1.e-13)
        print(name,d['counts']['pass'],round(wall(name),2),m['Pooled'])
        if name in oracle:
            h=headrooms(name)
            print('headroom',min(h.values()),max(h.values()))
            assert all(15<=v<=24 for v in h.values()),[(k,v) for k,v in h.items() if v<15 or v>24]
    for panel in ['dev','fresh']:
        name='timing-'+panel
        d=receipt(name)
        assert d['reward']==1 and d['metrics']==receipt(panel+'1')['metrics']
        assert (out/name/'inputs.log').read_text().count(': OK')>=19
        assert wall(name)<=300,wall(name)
        if panel=='fresh':
            assert (out/name/'workloads.py').read_text()==(out/'fresh1'/'workloads.py').read_text()
        print(name,wall(name),1200/wall(name))
    for prefix in ['dev','fresh']:
        one,two=[receipt(prefix+suffix) for suffix in '12']
        assert one['metrics']==two['metrics']
        assert [c for i,c in enumerate(one['cases']) if i!=5]==[c for i,c in enumerate(two['cases']) if i!=5]
    assert receipt('fresh1')['metrics']!=receipt('dev1')['metrics']
    for name in ('fresh1','dev1'):
        assert receipt(name)['metrics']==receipt('expanded/'+name)['metrics']
    assert receipt('repeat_capture')['reward']==1
    assert receipt('repeat_capture')['metrics']!=receipt('dev1')['metrics']
    subprocess.run(['sha256sum','--quiet','-c',out/'confirm.sha256'],cwd=base,check=True)
    subprocess.run(['sha256sum','--quiet','-c',out/'validation.sha256'],cwd=base,check=True)
    for name,seed in confirmatory.items():
        confirm=receipt(name)
        assert confirm['reward']==1 and confirm['counts']['pass']==36
        assert (out/name/'workloads.py').read_text()==re.sub('BASE_SEED = [0-9]+',f'BASE_SEED = {seed}',source)
        assert (out/name/'inputs.log').read_text().count(': OK')>=19
        assert sorted((x['regime'],x['index']) for x in confirm['metrics']['subjects'])==sorted((r,i) for r in regimes for i in range(panel_size))
        assert wall(name)<=300, (name,wall(name))
    for n in [*confirmatory,"repeat_capture"]:
        h=headrooms(n)
        print(n,"margin range",min(h.values()),max(h.values()),"outside 15–24%",[(key,v) for key,v in h.items() if not 15<=v<=24])
    _,margin=aggregate_validation()
    print("Four-seed validation mean margin range",min(margin.values()),max(margin.values()))
    print('All reward, determinism, serial timing and digest checks passed.')


if __name__=='__main__':
    main()
