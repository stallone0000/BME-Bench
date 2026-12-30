import ast
from pathlib import Path
from statistics import mean
all_values=[]
for name in ('devFinal1','blind1','unseenFinal'):
    rows=[ast.literal_eval(line)['values'] for line in Path('evidence',name,'log').read_text().splitlines() if "'values':" in line]
    print(name,len(rows))
    if rows:
        values=[op(col) for op in (mean,max) for col in zip(*rows)]
        print(*(round(x,6) for x in values))
        all_values.append(values)
for col in zip(*all_values):
    print('Range',round(max(col)/.85,5), round(min(col)/.76,5))
