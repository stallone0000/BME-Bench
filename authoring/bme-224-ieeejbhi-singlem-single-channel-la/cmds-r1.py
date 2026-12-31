from pathlib import Path
import json,glob
cmds=[i for i in [json.loads(l)['payload'].get('item',{}) for l in open(glob.glob('synth/harbor-jobs/bme-sol-bme-224*singlem-r1*/**/*.jsonl',recursive=True)[0])] if i.get('type')=='CommandExecution']
