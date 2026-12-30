import sys,json
for s in json.load(open(sys.argv[1]))['steps']:
    i=s['step_id']
    if i not in [10,11,13,19,27,29,36,38,41,45,49,53,59,63,67,72]:continue
    x=s['tool_calls'][0]['arguments']['input'].split('`')[1].replace('\\\\','\\').replace('/workspace/','')
    print('# step',i)
    for line in x.splitlines():
        if line.startswith(('python3 smoke','python3 /tmp/','file tag')):break
        if i in (11,67) and line.startswith('python3 -'):break
        if line.startswith(('gcc ','cp ')):continue
        print(line)
