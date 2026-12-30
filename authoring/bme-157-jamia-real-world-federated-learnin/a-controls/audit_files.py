"""Check the public surface and write the SHA-256 handoff."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib

here = Path(__file__).resolve().parent
author = here.parent
task = author.parents[1] / "tasks" / author.name
seed = json.loads((author / "seed_spec.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    for key, name in [('local_paper_pdf','paper.pdf'), ('local_paper_txt','paper.txt'), ('local_repo_dir','upstream-repo')]:
        assert (author / name).is_symlink() and (author / name).samefile(seed[key])
    assert (author / "paper.txt").stat().st_size >= 14000
    assert subprocess.check_output(['git','-C',str(author / 'upstream-repo'),'rev-parse','HEAD'], text=True).strip() == seed['head_sha']
    meta = tomllib.loads((task / "task.toml").read_text())
    assert meta['metadata'] == dict(author_name='BME-Bench', difficulty='hard', category='T11_BHI')
    assert meta['environment'] == dict(cpus=2, memory_mb=4096, storage_mb=8192)
    assert meta['verifier'] == dict(timeout_sec=1200.0) and meta['agent']['timeout_sec'] == 3600
    assert not (task / 'environment/docker-compose.yaml').exists()
    assert (task/'environment/Dockerfile').read_text().splitlines()[0] == 'FROM '+seed['base_image']
    public = [task / "instruction.md", task / "task.toml"] + sorted(p for p in (task / "environment").rglob("*") if p.is_file())
    infrastructure = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|/home/|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun', re.I)
    provenance = re.compile(r'https?://|github|gitlab|arxiv|biorxiv|medrxiv|jamia|ocae259|10\.1093|2405\.09409|real-world federated learning in radiology|bme-157|a-controls|racoon|\b(DKFZ|Charité|UKM|UKK|UKKI|UKSH|UKF|TUM|LMU|UME|Bujotzek|Akünal|Denner|Neher|Zenk|Frodl|Jaiswal|Kim|Krekiehn|Nickel|Ruppel|Both|Döllinger|Opitz|Persigehl|Kleesiek|Penzkofer|Maier-Hein|Braren|Bucher)\b', re.I)
    for p in task.rglob('*'):
        assert not p.is_symlink() and p.name != '__pycache__' and p.suffix != '.pyc', p
        if not p.is_file():
            continue
        s = p.read_text()
        assert not infrastructure.search(s), p
        if p in public:
            # "both" is also a common conjunction. Check for the full name separately.
            hits = [m[0] for m in provenance.finditer(s) if m[0].lower() != "both"]
            assert not hits and "marcus both" not in s.lower(), (p,hits)
        if p.suffix == '.py':
            ast.parse(s)
    assert not re.search(r'/tests/|/logs/verifier|verify_suite|independent_generator', (task/'solution/solve.sh').read_text())
    source = ast.parse((task / "tests/verify_suite.py").read_text())
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in source.body
              if isinstance(n, ast.Assign) and (getattr(n.targets[0], 'id', '').startswith('EXPECTED_') or getattr(n.targets[0], 'id', '') == 'SLA_LIMITS')}
    for key, path in [('CONTRACT','CONTRACT.md'), ('SMOKE','smoke/run_smoke.py'), ('BACKEND','fedrad/runtime/local_backend.py')]:
        assert values['EXPECTED_'+key+'_SHA256'] == sha(task / 'environment' / path)
    rows = re.findall(r"^\| [^|]+ \| ([\d.]+) \| ([\d.]+) \|$", (task / 'environment/CONTRACT.md').read_text(), re.M)
    assert len(rows) == 6 and [tuple(map(float,row)) for row in rows] == [(r['pooled'],r['worst']) for r in values['SLA_LIMITS'].values()]
    header = f"""# Public handoff after Role A repair

All {len(public)} public files are UTF-8 text. The public scan found no paper identifiers, author attribution, institutional names or URLs. The entire task tree passed the infrastructure and cache scan. There are no packaged archives or binary fixtures. The sole smoke script generates a temporary calibration insert. The backend and smoke hashes are unchanged. All three immutable hashes and all twelve cost limits agree with the verifier.

The environment uses two ARM64 CPU cores and the neuro-signal base. No GPU or external service is required. The verifier timeout is 1200 seconds.

| SHA-256 | Relative file | Bytes |
|---|---|---:|
"""
    (author / 'PUBLIC-HANDOFF.md').write_text(header + ''.join(f'| `{sha(p)}` | `{p.relative_to(task)}` | {p.stat().st_size} |\n' for p in public))
    print(len(public), "public files checked")


if __name__ == '__main__':
    audit()
