import json, sys, glob, os

log = glob.glob(sys.argv[1] + "/agent/sessions/*/*/*/*")[0]
log = os.path.abspath(log)
os.chdir(sys.argv[2])
for i, l in enumerate(open(log)):
    if i not in (47, 56, 96, 146, 163, 185, 211, 301):
        continue
    p = json.loads(l)["payload"]["input"]
    part = p.split("<<'PY'\n")[1].split("\nPY")[0].replace("\\\\", "\\") + "\n"
    if i in (47, 56):
        open("method.py", "w" if i == 47 else "a").write(part)
    else:
        if i == 301:
            assert os.stat("method.py").st_size == 22559 and len(open("method.py").readlines()) == 454
        exec(part, {})
