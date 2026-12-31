from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
def pack(name,py):
    script='''#!/bin/bash
set -eu
cd /workspace
cat >/tmp/local_transfer.inc <<'CPP'
'''+(a/'transfer').read_text()+'''CPP
sed -i '/TODO/r /tmp/local_transfer.inc' poly_utils.h
sed -i "/TODO/d" poly_utils.h
rm /tmp/local_transfer.inc
cat >estimate.py <<'PYTHON'
'''+py+'''PYTHON
'''
    name.write_text(script)
    name.chmod(0o755)
read=lambda k:(a/k).read_text()
pack(t/'solution/solve.sh',read('common.py')+read('oracle'))
c=a/'a-controls'
pack(c/'strong_competent_baseline.sh',read('common.py')+read('circular'))
pack(c/'robust_sparse.sh',read('common.py')+read('strong'))
pack(c/'decoupled_or_static.sh',read('static'))
(c/'nop.sh').write_text('#!/bin/bash\nexit 0\n')
(c/'standalone_bypass.sh').write_text("""#!/bin/bash
set -eu
cat >/workspace/estimate.py <<'PYTHON'
"""+read('common.py')+read('oracle')+'PYTHON\n')
for file in c.glob('*.sh'): file.chmod(0o755)
