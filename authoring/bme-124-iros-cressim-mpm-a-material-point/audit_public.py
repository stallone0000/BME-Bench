from pathlib import Path
import hashlib,re,os
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
public=sorted(p for p in t.rglob('*') if p.is_file() and
              (p.parent==t or t/'environment' in p.parents))
files=[p for p in t.rglob('*') if p.is_file()]
forbidden=rb'(cressim|yafei|tavakoli|mahdi|\biros\b|\bieee\b|2502\.18437|\bdoi\b|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|/home/)'
for p in files:
    assert not p.is_symlink()
    name=p.relative_to(t).as_posix()
    assert not re.search(forbidden,name.encode()+b'\n'+p.read_bytes(),re.I),name
    assert p.suffix not in ['.gz','.zip','.pyc','.o']
print(len(public),'public files;',len(files),'total files scanned')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(t).as_posix()
(a/'PUBLIC-HANDOFF.md').write_text('''# Anonymous workspace handoff for Round 3

The public set consists of the two root files and every file in environment. Paths below are relative to the task root. The image uses the CPU path, with root preserved for Harbor. Only smoke.sh supplies public sample data. Keep tests and solution outside the build context. Give participants instruction.md and the workspace built from environment alone. Never mount authoring material or control code in participant sessions.

The contract is the complete specification for the three edits (`core/constitutive_models.h`, `core/mpm_rigid_contact.h`, `identify.cpp`). The local one-particle smoke checks output length and finiteness. It has no calibration examples from the scoring panel. The fixed API includes irreversible distortional strain softening (`peakStrain`), stick-slip axial shear yield contact, per-step tensile impulses, cumulative payout history, and two acquisition schedules (`phase` and three-state `bank`). All acceptance rules, including the six duration limits per error and the pooled limits, are in the contract. No network, GPU, additional downloads or installation are required.

All '''+str(len(files))+''' task files including raw fixture bytes and relative names passed audit_public.py. Review found zero paper, author, venue, paper identifier, source URL, private path, account, host, group or mirror leaks. No archives or source symlinks occur in the task. The task directory identifier is assigned externally and must not be shown to participants. Preserve the accompanying UPSTREAM-LICENSE in the source distribution. This internal blinded workspace must not be distributed alone.

## SHA-256

```text
'''+'\n'.join(map(digest,public))+'\n```\n')
(a/'private-files.sha256').write_text('\n'.join(map(digest,sorted(set(files)-set(public))))+'\n')
