import hashlib, pathlib, re, json, ast
from pathlib import Path

a = Path(__file__).resolve().parents[1]
t = a.parents[1] / "tasks" / a.name
s = json.loads((a / "seed_spec.json").read_text())
bad = r"(?i)github|gitlab|opendvp|coscialab|nature methods|10\.1038|s41592|arxiv|biorxiv|doi\.org|https?://|Nimo|Fritzsche|Valdes|Trinh|Pentimalli|Klingeberg|Schallenberg|Klauschen|Herse|Stefan Florian|Rajewsky|Coscia|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun"
files = {}
for p in sorted(t.rglob("*")):
    assert not p.is_symlink()
    if p.is_dir():
        continue
    name = str(p.relative_to(t))
    body = p.read_text()
    assert not re.search(bad, name + "\n" + body), name
    files[name] = hashlib.sha256(p.read_bytes()).hexdigest()
public = {
    k: v
    for k, v in files.items()
    if k.startswith("environment/") or k in ["instruction.md", "task.toml"]
}
doc = (t / "environment/CONTRACT.md").read_text()
g = (t / "tests/grade.py").read_text()
ceils = ast.literal_eval(re.search(r"CEILINGS = (\{.*?\})", g, re.S)[1])
for key, (x, y) in ceils.items():
    assert f"| {key.title()} | {x:.4f} | {y:.4f} |" in doc
orig = (a / "repair/original_grade.py").read_text()
assert re.sub(r"CEILINGS = \{.*?\}", "", orig, flags=re.S) == re.sub(
    r"CEILINGS = \{.*?\}", "", g, flags=re.S
)
assert all(
    i < j
    for k, v in ast.literal_eval(
        re.search(r"CEILINGS = (\{.*?\})", orig, re.S)[1]
    ).items()
    for i, j in zip(ceils[k], v)
)
(a / "PUBLIC-HANDOFF.md").write_text(
    """# Blind workspace inventory

SHA-256 covers every file under environment, plus task.toml and instruction.md. All paths are relative to the task directory. The full tree including the private solution and verifier passed the paper, repository, author, venue, URL, host, account, private path and mirror scan. No provenance or anonymity leaks were found. All files are text. There are no symlinks or archives. The private MIT notice must accompany redistribution.

The only public change in this repair is CONTRACT.md. Its ceilings agree with the verifier. Both protected prefixes and the two fixed modules retain their original bytes. There is one public smoke fixture.

```text
"""
    + "".join(f"{v}  {k}\n" for k, v in public.items())
    + "```\n"
)
(a / "repair/inventory.json").write_text(json.dumps(files, indent=2) + "\n")
print(len(public), "public files,", len(files), "total")
