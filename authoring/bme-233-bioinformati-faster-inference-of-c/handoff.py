import hashlib, json, re
from pathlib import Path

s = json.loads(Path("seed_spec.json").read_text())
root = Path("../../tasks") / s["task_id"]
allfiles = sorted(p for p in root.rglob("*") if p.is_file())
pub = [
    p
    for p in allfiles
    if p.relative_to(root).parts[0] in {"environment", "instruction.md", "task.toml"}
]
assert len(pub) == 9
for p in allfiles:
    assert not p.is_symlink()
    z = p.read_bytes().decode("utf8", "ignore").lower()
    for word in [
        "shiqilong",
        "stallone",
        "hongyisen",
        "zhousongtang",
        "spark-7873",
        "labdata",
        "/data/shared",
        "pypi.tuna",
        "mirrors.tuna",
        "tsinghua.edu",
        "hf-mirror",
        "aliyun",
        "github",
        "gitlab",
        "biorxiv",
        "arxiv",
        "10.1093",
        "10.1101",
        "momi",
        "demestats",
        "bioinformatics",
        s["title"].lower(),
        s["head_sha"],
    ]:
        assert word not in z, (p, word)
    if p.name != "NOTICE":
        assert not re.search(
            r"dilber|terhorst|liang|junyan|jthlab|2024\.03\.26\.586844", z
        )
assert (root / "solution/NOTICE").read_bytes() == Path("MIT.txt").read_bytes()
hashes = "\n".join(
    f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}" for p in pub
)
Path("PUBLIC-HANDOFF.md").write_text(f"""# Public handoff for Round 2

All {len(pub)} public files are listed below relative to the task root. SHA-256 was computed over raw bytes after the final build. No public attribution, paper identifiers, repository links, host or user names, internal paths, mirrors, caches, links or archives were found. The complete task tree was also checked for forbidden host and mirror strings. The required MIT notice travels in the private solution bundle. Keep the solution and tests outside the agent build context.

```text
{hashes}
```

The recurrent spectrum service now checks the response to an ancestral split and interactions between odd and even exchange intervals. The five replay scores and both sets of limits are defined in environment/CONTRACT.md. The CPU-only image exposes one shape fixture. Keep the public files byte-for-byte unchanged. The grader pins the package initializer and operators and requires edits to both starter modules.
""")
