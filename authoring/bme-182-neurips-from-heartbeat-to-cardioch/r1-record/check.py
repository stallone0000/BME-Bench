"""Cross-check frozen package, proof of operator identity and numerical evidence."""
import subprocess
import sys
import re
from pathlib import Path
import ast
import hashlib
import tomllib

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
en=t/'environment'
subprocess.run([sys.executable,'prove.py'],cwd=a,check=True)
for p in t.rglob('*.py'):
    compile(p.read_text(),str(p),'exec')
for p in t.rglob('*.sh'):
    subprocess.run(['bash','-n',p],check=True)
    assert p.stat().st_mode&0o111
text=(en/'CONTRACT.md').read_text()
header, *rows=text.split('Pooled limit | Each regime |')[1].strip().splitlines()
nums=[[float(e) for e in row.split('|')[2:4]] for row in rows[:6]]
def constants(file):
    items = ast.parse((t/'tests'/file).read_text()).body
    return {x.targets[0].id: ast.literal_eval(x.value) for x in items
            if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)
            and x.targets[0].id in {'POOLED_LIMITS','REGIME_LIMITS','TIME_LIMIT_SEC',
                                     'MEM_LIMIT_MIB','LANES','BEATS','REGIME_SPECS'}}
limits=constants('reference_instrument.py')
for i,key in enumerate(('POOLED_LIMITS','REGIME_LIMITS')):
    assert [z[i] for z in nums]==list(limits[key].values())
extended_line=next(node for node in ast.parse((t/'tests'/'reference_instrument.py').read_text()).body
                   if isinstance(node,ast.Assign) and node.targets[0].id=='EXTENDED_LIMITS')
special={k.arg:ast.literal_eval(k.value) for k in extended_line.value.keywords}
assert list(special.values())==[float(i) for i in re.findall(r'([0-9.]+) mV',text.split('change ceilings are ')[1].split(' respectively')[0])]
budget=constants('run_verifier.py')
for key,unit in [('TIME_LIMIT_SEC','seconds'), ('MEM_LIMIT_MIB','MiB')]:
    assert f'{budget[key]:g} {unit}' in text
reg=constants('regimes.py')
assert len(reg['REGIME_SPECS'])==6 and f"{reg['LANES']} rigs and {reg['BEATS']} ticks" in text
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
assert not (en/'docker-compose.yaml').exists()
manifest=(a/'PUBLIC-HANDOFF.md').read_text()
files={p.relative_to(t).as_posix() for p in [t/'task.toml',t/'instruction.md',*en.rglob('*')] if p.is_file()}
for hx, name in re.findall(r'^([a-f0-9]{64})  (.+)$',manifest,flags=re.M):
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==hx
    files.remove(name)
assert not files
print('All public hashes, code syntax, CPU metadata and 14 contract accuracy thresholds verified.')

if '--results' in sys.argv:
    from stats import load, fingerprint, failures
    def checked(n):
        r=load(n)
        assert r['pooled_limits']==limits['POOLED_LIMITS']
        assert r['regime_limits']==limits['REGIME_LIMITS']
        assert r['extended_limits']==dict(limits['REGIME_LIMITS'],**special)
        assert float((a/'results'/'r1'/n/'verifier'/'reward.txt').read_text())==r['reward']
        return r

    for suite in ('gate_dev','gate_fresh','gate_unseen','gate_confirm'):
        repeats=[checked(suite+str(i)) for i in (1,2)]
        for r in repeats:
            for c in r['cases']:
                if c['name']=='accuracy_limits':
                    key='extended_limits' if c['family'] in ('reference','compound','contact') else 'regime_limits'
                    assert c['detail']['limits']==r[key]
                if c['name'].startswith('reset_replay_'):
                    assert c['detail']['max_abs_diff']==0
        assert fingerprint(repeats[0])==fingerprint(repeats[1])
        for r in repeats:
            assert r['reward']==1 and r['counts']['pass']==27 and r['elapsed_sec']*4<=570
            margin=[]
            for k,x in r['pooled_metrics'].items():
                local=[1-c['detail']['metrics'][k]/c['detail']['limits'][k] for c in r['cases'] if c['name']=='accuracy_limits']
                assert len(local)==6 and max(local)<=.28
                recomputed=sum(v[k] for v in r['regime_metrics'].values())/6
                assert abs(x-recomputed)<1.e-12
                margin.extend([1-x/r['pooled_limits'][k],min(local)])
            mem=next(c['detail'] for c in r['cases'] if c['name']=='memory_budget')
            margin.append(1-mem['sum_peak_rss_mib']/mem['limit_mib'])
            assert .15<=min(margin)<=max(margin)<=.24,margin
            print(suite,r['elapsed_sec'],min(margin),max(margin),fingerprint(r))
    import json
    archived=json.loads((a/'a-controls'/'r0_winner'/'harbor-results.json').read_text())
    replay=load('r0_positive')
    assert replay['reward']==archived['reward']==1
    for key in ('counts','pooled_metrics','regime_metrics'):
        assert archived[key]==replay[key]
    for f in ('acquisition.py','ecg_mesh_model.py'):
        w=a/'a-controls'/'r0_winner'
        assert hashlib.sha256((w/f).read_bytes()).hexdigest() in (w/'replay.log').read_text()
    print('Archived winner matches original Harbor pooled and regime values exactly.')
    for name in ('winner','strong_competent_baseline','decoupled_or_static',
                 'nop','standalone_bypass','joint_cauchy','no_memory'):
        r=checked('gate_'+name)
        assert r['reward']==0
        if name in ('nop','standalone_bypass'):
            assert 'NotImplementedError' in str(r['cases'][-1]['detail'])
        else:
            assert len(r['regime_metrics'])==6
            assert all(c['passed'] for c in r['cases'] if c['name']!='accuracy_limits'
                       and not c['name'].startswith('pooled_'))
            if name=='winner':
                assert all(len(c['detail']['failed'])==6 for c in r['cases'] if c['name']=='accuracy_limits')
            assert len(failures(r))>=(4 if name=='strong_competent_baseline' else 1)
        print(name,r['reward'],failures(r))
