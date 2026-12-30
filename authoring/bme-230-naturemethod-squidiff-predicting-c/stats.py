import sys, json
from pathlib import Path
def arr(file,kind):
    return json.loads(next(l[len(kind)+1:] for l in Path(file).read_text().splitlines() if l.startswith(kind+' ')))
if __name__ == '__main__':
    for f in sys.argv[1:]:
        for k in ['means','maxima']:
            print(f,k,*(round(x,6) for x in arr(f,k)))
