from pathlib import Path
p = Path('/workspace/clt_infer/monitor.py')
s = p.read_text()
s = s[:s.index('class Monitor:')] + Path('/control/model.py').read_text() + s[s.index('\ndef main():'):]
p.write_text(s)
