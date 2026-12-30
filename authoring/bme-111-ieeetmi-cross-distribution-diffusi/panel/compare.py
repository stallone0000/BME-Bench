from score import *
for path in sys.argv[1:]:
 d=results(path)
 print(path)
 for i in range(12):
    print(i,*[round(c['value']*1e6) for c in d['cases'] if c['name'].startswith(str(i)+'/') and 'value' in c])
