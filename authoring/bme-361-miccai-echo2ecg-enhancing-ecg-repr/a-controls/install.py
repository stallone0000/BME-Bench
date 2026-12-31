from pathlib import Path
import sys
for path, name in [('EchoViewAggregator.py','echo'),('processing.py','ecg')]:
    file = Path(path)
    text = file.read_text()
    key = '        raise NotImplementedError' if name == 'echo' else '    raise NotImplementedError'
    file.write_text(text.replace(key,Path('/controls/'+sys.argv[1]+'_'+name+'.inc').read_text()))
