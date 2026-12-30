from pathlib import Path
p=Path('tests/verify_hidden.py')
s=p.read_text().replace('    "preview": 0.', '    "switch": 0.003,\n    "preview": 0.')
s=s.replace('    return {\n        "finite":','''    checkpoints = (np.arange(n) % 32 == 31) | (tail == 4)
    return {
        "switch": float(np.square(drive[checkpoints,0]-drive[checkpoints,1]).mean()),
        "finite":''').replace('                "preview": ev','                "switch": ev["switch"],\n                "preview": ev')
p.write_text(s)
p=Path('solution/solve.sh')
s=p.read_text().replace('tail.sum())**.45])','tail.sum())**.45,\n                         32. * ((tail == 4) | (np.arange(n)%32 == 31))])')
p.write_text(s)
p=Path('solution/kernel.cpp')
s=p.read_text().replace('W=768','W=192').replace('double read,tail;', 'double read,tail,checkpoint;')
s=s.replace('            obs.v[i+3]', '''            h.h[i][i]+=w.checkpoint;
            h.h[i+3][i+3]+=w.checkpoint;
            h.h[i][i+3]-=w.checkpoint;
            h.h[i+3][i]-=w.checkpoint;
            obs.v[i+3]''').replace('fine=0, peak=0','fine=0, gap=0, peak=0').replace('fine+=v*v;','fine+=v*v;\n                    gap+=square(u-v);').replace('tail)*fine','tail)*fine+w[t].checkpoint*gap')
p.write_text(s)
