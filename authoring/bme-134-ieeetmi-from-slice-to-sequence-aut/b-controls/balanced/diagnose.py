from pathlib import Path
import tempfile,sys
exec(Path('/tests/grade.py').read_text().split('tmp=Path(sys.argv')[0])
with tempfile.TemporaryDirectory() as temp:
    folder=Path(temp)
    scans=[]
    for r in (9,11):
        for k in range(8):
            g,s,b,f=generate(r,k)
            np.savez(folder/f'{len(scans)}.npz',spacing=s,blur=b,**f)
            scans.append((g,s[0],b))
    sys.argv=['worker',temp]
    exec(Path('/tests/worker.py').read_text().replace('range(96)','range(16)'),{})
    print('| Regime | k | Center mm | Displacement | Sections | Steps |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,(g,p,b) in enumerate(scans):
        m=score(g,validate(np.load(folder/f'p{i}.npy')),p,b)
        print('|',names[9+2*(i//8)],'|',i%8,'|',np.mean(m[2]),'|',np.mean(m[5]),'|',len(m[2]),'|',len(m[5]),'|')
