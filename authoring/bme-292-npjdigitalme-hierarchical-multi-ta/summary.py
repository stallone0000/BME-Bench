from pathlib import Path
import json,sys
base=Path(__file__).parent
t=base.parent.parent/'tasks'/base.name
exec((t/'tests/limits.py').read_text())
def read(file):
    text=(base/file).read_text()
    row=json.loads(next(x[7:] for x in text.splitlines() if x.startswith('RESULT ')))
    peaks=list(map(max,zip(*row['regimes'])))
    print(file)
    for value,limits in [(row['pooled'],POOLED),(peaks,CAPS)]:
        print(' '.join(f'{x:.6f}' for x in value), ' '.join(f'{100*(1-x/y):.2f}%' for x,y in zip(value,limits)))
    print([''.join(m for m,x,y in zip('LWG DH'.replace(' ',''),v,CAPS) if x>y) for v in row['regimes']])
if __name__=='__main__':
    for file in sys.argv[1:]:
        read(file)
