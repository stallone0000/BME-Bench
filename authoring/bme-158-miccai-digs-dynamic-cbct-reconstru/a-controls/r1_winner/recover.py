"""Extract only the workspace mutations from the recorded completed commands."""
import json,sys,shlex
for i,l in enumerate(open(sys.argv[1])):
    last={28:223,43:378,57:32,62:95,80:21,92:9,93:1}.get(i)
    if last:
        item=json.loads(l)['item']
        assert i==92 or item["exit_code"]==0
        cmd=shlex.split(item['command'])[2]
        print('\n'.join(cmd.splitlines()[:last]).replace('/tmp/panel_', './panel_'))
