import csv
from pathlib import Path
a=Path(__file__).resolve().parent
test=a.parents[1]/'tasks'/a.name/'tests'
with (a/'upstream-repo/example/example_result/metadata_true.csv').open() as f:
    rows=list(csv.DictReader(f))
classes=sorted(set(r['cell_class'] for r in rows))
with (test/'geometry.csv').open('w') as f:
    for r in rows:
        print(r['coord_X'],r['coord_Y'],classes.index(r['cell_class']),sep=',',file=f)
