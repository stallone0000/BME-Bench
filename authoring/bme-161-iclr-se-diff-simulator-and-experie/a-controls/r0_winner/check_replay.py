"""Compare the printed final source excerpts to the recovered winner."""
import json
import sys
from pathlib import Path

steps=json.load(open(sys.argv[1]))["steps"]
out=json.loads(next(i for i in steps if i["step_id"]==65)["observation"]["results"][0]["content"].split("Output:\n\n")[1])["output"]
code=(Path(__file__).parent/"utils/calibration.py").read_text().splitlines(keepends=True)
assert out.endswith("".join(code[109:206]+code[-48:]))
print("verified final excerpts")
