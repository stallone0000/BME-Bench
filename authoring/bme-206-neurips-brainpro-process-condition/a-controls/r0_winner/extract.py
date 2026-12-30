from pathlib import Path
import json,sys
# Last numbered source dump of the winning trial, item 49, lines 75 through EOF.
def extract(log,starter,session):
    for line in Path(log).read_text().splitlines():
        if not line.startswith('{'):
            continue
        i=json.loads(line).get('item',{})
        if i.get('id')=='item_49' and i.get('status')=='completed':
            lines=i['aggregated_output'].splitlines(keepends=True)
            assert [int(s.split('\t',1)[0]) for s in lines]==list(range(75,405))
            body=''.join(s.split('\t',1)[1] for s in lines)
            prefix=Path(starter).read_text().splitlines(keepends=True)
            assert body.startswith(''.join(prefix[74:81]))
            result=''.join(prefix[:74])+body
            patches=[]
            for line in Path(session).read_text().splitlines():
                call=json.loads(line).get("payload",{}).get("input","")
                if '*** Update File: /workspace/spatial.py' in call:
                    patches.append(call.split('*** Update File: /workspace/spatial.py')[1].split('*** End Patch')[0])
            assert len(patches)==2
            for patch in patches:
                for chunk in patch.split('@@\n')[1:]:
                    before=''.join(x[1:] for x in chunk.splitlines(True) if x[0]!='+')
                    after=''.join(x[1:] for x in chunk.splitlines(True) if x[0]!='-')
                    assert result.count(before)==1
                    result=result.replace(before,after)
                if patch==patches[0]:
                    assert len(result.encode())==20897
            Path(__file__).with_name('spatial.py').write_text(result)
            return
    raise LookupError
extract(*sys.argv[1:])
