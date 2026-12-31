from pathlib import Path
import sys
target=Path(sys.argv[1])
source=Path(sys.argv[2])
s='''#!/bin/bash
set -eu
cd /workspace
'''
for path,src in [('adjoint.cpp','adjoint.cpp'),('gaussian_renderer/__init__.py','prepare'),('scene/gaussian_model.py','fit')]:
 if not (source/src).exists(): continue
 if src=='adjoint.cpp':
    s+=f"cat > {path} <<'SOURCE'\n"
 else:
    s+=f'''sed -i '/^ *raise NotImplementedError/d' {path}
cat >> {path} <<'SOURCE'
'''
 s+=(source/src).read_text().rstrip()+'\nSOURCE\n'
target.write_text(s)
target.chmod(0o755)
