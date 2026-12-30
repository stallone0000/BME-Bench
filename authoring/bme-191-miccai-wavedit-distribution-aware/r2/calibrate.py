from pathlib import Path
from stats import read
import sys, statistics

a = Path(__file__).resolve().parents[1]
t = a.parents[1] / "tasks" / a.name
data = read(a / "records/r2" / sys.argv[1])
s = "CEILINGS = {\n"
table = ""
for name in ["pooled", "standard", "cortical", "focal", "thick", "noisy", "multiscale"]:
    values = [f"{statistics.mean(v) / 0.805:.3g}" for v in zip(*data[name])]
    s += f'    "{name}": (' + ", ".join(values) + "),\n"
    table += (
        "| "
        + ("Pooled mean" if name == "pooled" else name.title())
        + " | "
        + " | ".join(values)
        + " |\n"
    )
s += "}\n\n"
p = t / "tests/hidden_physics.py"
text = p.read_text()
p.write_text(text[: text.index("CEILINGS =")] + s + text[text.index("STUDY_SHAPES =") :])
(a / "r2/limits.md").write_text(table)
print(table)
