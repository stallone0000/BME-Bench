from pathlib import Path
import ast, hashlib, re, tomllib, json, stat

a = Path(__file__).parent.resolve()
t = a.parents[1] / "tasks" / a.name
seed = json.loads((a / "seed_spec.json").read_text())
public = [
    t / "instruction.md",
    t / "task.toml",
    *sorted((t / "environment").rglob("*")),
]
for f in t.rglob("*"):
    assert not f.is_symlink() and not f.name.startswith(".")
    if f.is_file():
        if f.suffix == ".py":
            ast.parse(f.read_text())
        if f.suffix == ".sh":
            assert f.stat().st_mode & stat.S_IXUSR
        forbidden = r"fluenceformer|ujunwa|mgboh|sultan|joshua kim|kundan|thind|dongxiao|\bzhu\b|arxiv|biorxiv|github|gitlab|\bmidl\b|2512\.22425|doi\b|pmlr|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna\.|tsinghua\.edu|hf-mirror|aliyun"
        assert not re.search(forbidden.encode(), f.read_bytes(), re.I), f
config = tomllib.loads((t / "task.toml").read_text())
assert config["environment"]["gpus"] == 0 and config["verifier"] == {
    "timeout_sec": 600.0
}
assert (t / "environment/Dockerfile").read_text().splitlines()[0] == "FROM " + seed[
    "base_image"
]
assert (t / "environment/field.f32").stat().st_size == 23225 * 4


def manifest(files):
    return "\n".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(t))
        for f in files
        if f.is_file()
    )


(a / "PUBLIC-HANDOFF.md").write_text(f"""# Public handoff

The public payload comprises the two task files and the complete environment below. Paths are relative to the task root. SHA-256 covers the original bytes, including the raw little-endian float32 parameters. No archive headers or weight metadata are present.

The full task tree was scanned for paper identifiers, author and venue strings, repository links, local identities and host paths, and mirror names. No matches. Only the mock interface check ships publicly. Keep the named upstream license with the private distribution records and supply it to recipients outside the blinded agent environment.

```text
{manifest(public)}
```
""")
print(manifest(public))
