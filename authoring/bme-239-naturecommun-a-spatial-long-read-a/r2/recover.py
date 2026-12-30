import sys,json,shlex
for i,line in enumerate(open(sys.argv[1])):
    if i in (15,19,23,50,76,96,100,106,110,119):
        e=json.loads(line)
        assert e['type']=='item.started'
        cmd=shlex.split(e['item']['command'])[2]
        end='EOF' if i<50 else 'PY'
        print('# line',i+1)
        print(cmd.split('\n'+end+'\n')[0].removesuffix('\n'+end)+'\n'+end)
