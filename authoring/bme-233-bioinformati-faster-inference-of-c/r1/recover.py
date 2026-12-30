import json, shlex, sys
from pathlib import Path
import ast

dest = Path(__file__).resolve().parents[1] / "a-controls/r0_winner"
for line in open(sys.argv[1] + "/agent/codex.txt"):
    x = json.loads(line).get("item", {})
    if x.get("exit_code") != 0:
        continue
    i = int(x["id"].split("_")[1])
    if i not in (6, 8, 19, 26, 30, 34):
        continue
    cmd = shlex.split(x["command"])[2]
    target = dest / ("migration.py" if i in (6, 30) else "lift.py")
    body = cmd.split("\n", 1)[1].split("\nPY\n", 1)[0]
    if i in (6, 8):
        target.write_text(body + "\n")
    else:
        # Replay the reviewed string replacements only, without shell or I/O.
        tree = ast.parse(body)
        assert ast.unparse(tree.body[0]) == f"p = 'sfs/{target.name}'"
        assert ast.unparse(tree.body[-1]) == "open(p, 'w').write(s)"
        code = "\n".join(ast.unparse(node) for node in tree.body[1:-1]).replace(
            "open(p).read()", "original"
        )
        ns = {"__builtins__": {}, "original": target.read_text()}
        exec(code, ns)
        target.write_text(ns["s"])
