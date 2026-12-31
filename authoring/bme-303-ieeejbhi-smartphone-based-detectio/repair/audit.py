from pathlib import Path
import re, ast, os, json, hashlib, subprocess, tomllib
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
cfg=json.loads((a/'seed_spec.json').read_text())
for attr,name in [('local_repo_dir','upstream-repo'),('local_paper_txt','paper.txt'),('local_paper_pdf','paper.pdf')]:
    assert (a/name).is_symlink() and (a/name).samefile(cfg[attr])
for p in ('solution/solve.sh','tests/test.sh'):
    subprocess.run(['bash','-n',t/p],check=True)
    assert os.access(t/p,os.X_OK)
subprocess.run(['python3',a/'handoff.py'],check=True)
assert (a/'all.sha256').read_bytes()==(here/'frozen.sha256').read_bytes()
subprocess.run(['sha256sum','--check','controls.sha256'],cwd=here,check=True)
for p in t.rglob('*'):
    if not p.is_file():continue
    assert not any(x.lower() in p.read_text().lower() for x in [cfg['title'],cfg['doi'],cfg['repo_url'],cfg['head_sha'],cfg['venue'],cfg['paper_url'],'Seunggyu','Seong-Eun','Biomedical and Health Informatics'])
    assert not re.search(r'\b(Nam|Jung|Kim)\b',p.read_text(),re.I)
for p in (t/'tests').iterdir():
    orig=(here/'original'/p.name).read_text()
    new=p.read_text()
    held=(here/'held'/p.name).read_text()
    if p.name=='verify_bme303.py':
        def strip(s):
            return re.sub(r'(?s)(POOLED|REGIME)_CEILINGS = \{.*?\}',r'\1',s)
        assert strip(orig)==strip(new)
        caps={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(new).body if isinstance(n,ast.Assign) and n.targets[0].id.endswith('_CEILINGS')}
        table=re.findall(r'\| (0\.\d{4}) \| (0\.\d{4}) \|',(t/'environment/CONTRACT.md').read_text())
        assert len(table)==6
        for k,v in enumerate(caps.values()):
            assert list(v.values())==[float(row[k]) for row in table]
    else:
        assert new==orig
    assert held==new.replace('MASTER_SEED = 20260303','MASTER_SEED = '+(here/'stress.seed').read_text().strip())
print('Verified symlinks, anonymous task manifest, controls, verifier delta, scoring limits and seed isolation.')
for path in (t/'tests').iterdir():
    text=path.read_text()
    assert (here/'held2'/path.name).read_text()==text.replace('MASTER_SEED = 20260303','MASTER_SEED = '+(here/'second.seed').read_text().strip())
seeds=(here/'locked/seeds').read_text().split()
assert len(set(seeds))==2 and seeds==[(here/name).read_text().strip() for name in ('stress.seed','second.seed')]
print('Both validation suites have independent master seeds and identical grading logic.')
for path in (t/'tests').iterdir():
    assert (here/'confirm'/path.name).read_text()==path.read_text().replace('MASTER_SEED = 20260303','MASTER_SEED = '+(here/'locked/confirmation').read_text().strip())
print('Verified additional post-calibration seed and isolation.')
