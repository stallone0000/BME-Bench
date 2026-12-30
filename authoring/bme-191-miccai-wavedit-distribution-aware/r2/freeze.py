import hashlib, secrets
from pathlib import Path

a = Path(__file__).resolve().parents[1]
t = a.parents[1] / "tasks" / a.name
records = a / "records/r2"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


files = sorted(p for p in t.rglob("*") if p.is_file())
with (records / "frozen.sha256").open("x") as f:
    for p in files:
        print(sha(p), " " + str(p.relative_to(t)), file=f)
seeds = (secrets.randbelow(10**9) + 10**8, secrets.randbelow(10**9) + 2 * 10**9)
print(seeds)
a.joinpath("r2/fresh.seeds").write_text(str(seeds) + "\n")
s = (t / "tests/grader_main.py").read_text()
a.joinpath("r2/fresh.py").write_text(s.replace("SEEDS = (106, 1207)", f"SEEDS = {seeds}"))
