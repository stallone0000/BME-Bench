from pathlib import Path
import json,sys
for f in sys.argv[1:]:
 d=json.loads(Path(f).read_text())
 print(f,d["counts"],d["errors"])
 for row in d["cases"]:
  print(row["family"],row["rep"],row["errors"]," ".join("%.7g"%(v or 0) for v in row.get("scores",{}).values()))
 print(d["pooled"])
