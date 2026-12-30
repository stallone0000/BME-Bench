from pathlib import Path
import re,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
rx=re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|cardiochoreography|from heartbeat|Time2Track|NeurIPS|arxiv|biorxiv|https?://|doi\b|github|gitlab|ziquan|tingting|guorong|chrisa142857|physiowave|uk biobank|ukbiobank|\bukb\b|\bbme-182\b',re.I)
pub=[t/'instruction.md',t/'task.toml',*sorted((t/'environment').rglob('*'))]
for path in t.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        hits=rx.findall(path.name+' '+path.read_text())
        assert not hits, (path, hits)
with open(a/'PUBLIC-HANDOFF.md','w') as out:
    print('# Round 2 public file manifest\n', file=out)
    print("The public interface is a one-beat stream with concurrent rows. The contract covers the two persistent stages, dual-path capture, collar reseating, retained work, cold starts and all scoring limits. The public smoke checks shapes on a zero-state example. Prior reviews and hashes are historical. The independent grader can use the six profile rows and the separate pool in CONTRACT.md.\n",file=out)
    print('SHA-256 over file bytes, paths relative to the task root. The full task tree passed the source attribution, host identifier, username, absolute host path and mirror scan. Public files were also inspected for indirect paper identification. No archives or symlinks in the task. Attribution and the original MIT notice are retained privately.\n\n```text',file=out)
    for path in pub:
        if path.is_file():
            print(hashlib.sha256(path.read_bytes()).hexdigest(), ' '+str(path.relative_to(t)),file=out)
    print('```',file=out)
