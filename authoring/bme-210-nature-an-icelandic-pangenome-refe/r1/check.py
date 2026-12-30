import sys,json
for f in sys.argv[1:]:
 try:s=json.load(open(f))
 except:continue
 print(f,s['elapsed_sec'],s['reward'])
 for c in s['cases'][-8:]:print(c['id'],c['passed'], ' '.join(str(c['metrics'].get(i,'')) for i in ['Location','Path','Minor','Mixed','Transmission','Dosage','runtime_sec']),c['detail'][:60])
