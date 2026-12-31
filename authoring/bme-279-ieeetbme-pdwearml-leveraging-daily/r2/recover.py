from pathlib import Path
import re
with open('replay.sh','w') as f:
 print('set -eu',file=f)
 for i in [49,58,87,106,144,161,178,201,218,235,266,298,331,339,374,413,430,452,472]:
    c=Path(f'replay/{i}.txt').read_text().split(chr(96))[1]
    assert '$'+'{' not in c
    c=c.replace(chr(92)*2,chr(92)).replace('/tmp/wrist_', '../../r2/replay/wrist_')
    if i==161:c=c.split('cat >')[0]
    elif i==218:c=c.split('OPENBLAS')[0]
    else:c=c.split('\nPY\n')[0]+'\nPY' if '\nPY\n' in c else c
    print(c,file=f)
