"""Mechanical acceptance gate for the private evidence bundle."""
import hashlib
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
a = here.parent
root = a.parents[1]
task = root / 'tasks'/a.name
regimes = ['synchronous','contact_dropout','ocular_memory','crowded_fast','line_interference']
controls = ['r0_winner','strong_competent_baseline','short_memory','decoupled_or_static','standalone_bypass','nop']


def read(label):
    s=(here/(label+'.log')).read_text()
    row=json.loads(s[s.index('\n{\n')+1:])
    assert f"reward={row['reward']:.1f}\n" in s
    return row


def verify_archive():
    old=read('archive')
    original=next(root.glob('synth/harbor-jobs/bme-sol-bme-201-iclr-cbramod-a-c-r0-a1-1798618365/*/verifier/results.json'))
    def normalize(obj):
        if isinstance(obj,dict):
            return {k:normalize(v) for k,v in obj.items() if k not in ('elapsed_sec','peak_rss_mib')}
        if isinstance(obj,list):
            return list(map(normalize,obj))
        return obj
    assert old['reward']==1.0 and normalize(old)==normalize(json.loads(original.read_text()))
    for f in (a/'a-controls/r0_winner').glob('*.py'):
        assert f.name+' '+hashlib.sha256(f.read_bytes()).hexdigest() in (here/'winner.log').read_text()
    print('Exact match with archived 21-check trial after excluding time and RSS')


def frame_cases(result):
    return [c for c in result['cases'] if 'ratios' in c['details']]


def summarize(label):
    result=read(label)
    frames=frame_cases(result)
    failed=[f for f in regimes if result['families'][f]['fail']]
    surveys=[c for c in frames if c['id'].endswith('_e0')]
    return dict(reward=result['reward'],passed=result['counts']['pass'],total=result['counts']['total'],
                frames=len(frames),hard_pass=sum(c['details']['hard'] for c in frames),
                surveys_pass=sum(c['passed'] for c in surveys),frames_pass=sum(c['passed'] for c in frames),
                regimes_failed=failed,elapsed=result['elapsed_sec'],rss=result['peak_rss_mib'])


def main():
    verify_archive()
    frozen=(here/'frozen.sha256').read_text()
    for line in frozen.splitlines():
        digest,name=line.split()
        assert hashlib.sha256((task/name).read_bytes()).hexdigest()==digest
    public=(a/'PUBLIC-HANDOFF.md').read_text().split('~~~text\n')[1].split('~~~')[0]
    assert frozen.startswith(public) and len(public.splitlines())==8
    for line in public.splitlines():
        path=task/line.split()[1]
        assert not re.search(r'criss.cross|cbramod|github|wang|zhou|arxiv|tueg|iclr|https?://|/home/|/data/|spark|mirror|upstream',path.read_text(),re.I)
    assert (task/'tests/NOTICE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
    seed=int((here/'fresh-seed.txt').read_text())
    assert seed!=307921
    assert (here/'fresh.py').read_text()==(task/'tests/hidden_suite.py').read_text().replace('SEED = 307921',f'SEED = {seed}')
    audit=(here/'audit-locked.log').read_text()
    assert 'max forward and input gradient errors [0.0, 0.0]' in audit and 'equal state True' in audit
    assert len(re.findall(r'^standalone direct [1-5] True ',audit,re.M))==5
    assert audit.count('relative covariance error')==4
    summary={}
    for mode in controls:
        r=read(mode)
        s=summary[mode]=summarize(mode)
        assert r['reward']==0. and r['families']['integrity_and_boundary']['fail']==0
        assert r['elapsed_sec']<570 and r['peak_rss_mib']<=3072
        if mode not in ['nop','standalone_bypass']:
            assert s['frames']==50 and r['families']['calibration_adversarial']['fail']==0
            assert len(s['regimes_failed'])>=4
        if mode=='strong_competent_baseline':
            assert s['hard_pass']==50
        if mode=='short_memory':
            for x in frame_cases(r):
                assert x['passed']==(int(x['id'][-1])<3)
        if mode=='r0_winner':
            assert s['surveys_pass']==s['frames_pass']==10
            assert all(c['details']['ratios']['source_components']>1.255 for c in frame_cases(r) if not c['id'].endswith('_e0'))
        print(mode,s)
    for suite in ['dev','fresh']:
        margins=[]
        for num in [1,2]:
            label=f'{suite}-{num}'
            r=read(label)
            s=summary[label]=summarize(label)
            assert s['reward']==1. and s['passed']==64 and s['frames_pass']==50
            assert s['elapsed']*4<=570
            assert next(c for c in r['cases'] if c['id']=='determinism_rerun')['details']['max_relative_difference']==0
            peak=[c['details']['worst'] for c in r['cases'] if c['id'].endswith('_worst')]
            assert len(peak)==5
            for values,limit in [(r['aggregate_means'],1.22)]+[(v,1.255) for v in peak]:
                margins.extend(100*(1-v/limit) for v in values.values())
            print(label,s)
        assert frame_cases(read(suite+'-1'))==frame_cases(read(suite+'-2'))
        assert 15<=min(margins)<=max(margins)<=24
        print(suite,'identical per-frame evidence, margin range',min(margins),max(margins))
    (here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
