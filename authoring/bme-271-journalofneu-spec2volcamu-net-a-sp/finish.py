from report import *
import subprocess,hashlib
for label,lim in [('mean',pool),('peak',cap)]:
    for d in suites.values():
        for k,h,m in zip(axes,lim,d[label]):
            margin=1-m/h
            assert .15<=margin<=.28, (k,margin)
            if label=='mean': assert margin<=.24
        assert sum(.15<=1-m/h<=.24 for h,m in zip(lim,d[label]))>=4
assert all(not (a/p).is_file() or (a/p).is_symlink() for p in ['paper.pdf','paper.txt','upstream-repo'])
for label in ['dev','fresh']:
    assert read(label+'1')['digest']!=read(('fresh' if label=='dev' else 'dev')+'1')['digest']
for line in (a/'PUBLIC-HANDOFF.md').read_text().splitlines():
    if re.match('[a-f0-9]{64}  ',line):
        sha,path = line.split()
        assert hashlib.sha256((t/path).read_bytes()).hexdigest()==sha
assert 'Interface OK' in (a/'runs/metric-smoke').read_text()
assert 'Direct errors' in (a/'runs/metric-smoke').read_text()
status = dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],
              gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],
              real_system_mechanisms=['scalp spectral source unmixing with coherent artifact rejection',
                 'directional convolution and temporal attention on regional spectra',
                 'subject-specific hemodynamic calibration from paired BOLD volumes',
                 'four-direction spatial state scan with tissue masking'],
              wrong_controls_failed=4,strong_baseline_failed_regimes=n)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
