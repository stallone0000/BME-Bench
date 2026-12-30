import statistics as s
import sys
for file in sys.argv[1:]:
 rows=[list(map(float,row.split('[')[-1].split(']')[0].split())) for row in open(file) if '[' in row]
 print(file,len(rows))
 for fun in (s.mean,max):print([round(fun(c),6) for c in zip(*rows)])
