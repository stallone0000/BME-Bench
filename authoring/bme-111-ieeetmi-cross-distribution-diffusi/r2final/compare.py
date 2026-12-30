from pathlib import Path
import json
def read(folder):
    return json.loads((folder/'verifier/results.json').read_text())['cases']
for p in Path('calibration').glob('*'):
    if not p.is_dir():continue
    prev=read(p)
    cur=read(Path(p.name))
    assert len(prev)==len(cur)==356
    for a,b in zip(prev[:-1],cur[:-1]):
        if 'limit' in a:
            for c in (a,b):
                assert c["pass"] == (c["value"]<=c["limit"])
            if a["pass"]!=b["pass"]: print(p.name,a["name"],a["pass"],"to",b["pass"])
            a.pop("pass"); b.pop("pass")
            if a["name"].endswith("/calibration"):
                assert b.pop("limit")==.001795 and a.pop("limit")==.001785
            else:
                assert b.pop("limit")<=a.pop("limit")
        assert a==b,(p.name,a,b)
    print(p.name, 'identical measurements, decisions checked against each ceiling')
