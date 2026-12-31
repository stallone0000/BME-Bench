from pathlib import Path
import json

root = Path(__file__).resolve().parent
a = root.parents[1]
t = a.parents[1] / "tasks" / a.name
caps = json.loads((root / "preliminary/caps.json").read_text())
for row, new in zip(caps, [0.1168, 0.097, 0.089, 0.151, 0.13678]):
    old = caps[row]["Focal"]
    assert new <= old
    caps[row]["Focal"] = new
    for p in (
        t / "tests/generator.py",
        root / "fresh/generator.py",
        t / "environment/CONTRACT.md",
    ):
        fmt = ".5f" if p.suffix == ".md" else ""
        p.write_text(p.read_text().replace(format(old, fmt), format(new, fmt)))
(root / "caps.json").write_text(json.dumps(caps, indent=2) + "\n")
