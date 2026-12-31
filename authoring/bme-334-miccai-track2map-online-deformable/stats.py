from pathlib import Path
import math
def read(f):
    return [list(map(float,x.split()[1:])) for x in Path(f).read_text().splitlines() if len(x.split())==6 and x.split()[0].isdigit()]
def pooled(rows):
    return [math.sqrt(sum(x*x for x in col)/len(col)) for col in zip(*rows)]
def worst(rows):
    return list(map(max,zip(*rows)))
