from pathlib import Path
f=Path('solution/back_pro.py')
s=f.read_text()
s=s.replace('        return (atlas+', '        for st in states: print(st.shift, st.x[:5].cpu().numpy().round(3),end=" ")\n        print("active",int((weights[28:]>.3).sum()))\n        return (atlas+')
Path('/data/shared/benchmarks/bme-bench/authoring/bme-179-miccai-psct-net-geometry-aware-ped/a-controls/diag.py').write_text(s)
