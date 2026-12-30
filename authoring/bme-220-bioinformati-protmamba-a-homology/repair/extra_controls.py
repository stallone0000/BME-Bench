"""Assemble the independent forward-beam control and the calibration-only bypass."""
import runpy, tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
builder = runpy.run_path(str(root/'b-controls/run_controls.py'))
for name,mode in [('forward_beam','ctrl4_strong_competent_baseline'),
                  ('dummy_calibrate','ctrl2b_compress_only_bypass')]:
    with tempfile.TemporaryDirectory(dir=root/'repair') as temp:
        folder=Path(temp)/'ws'
        builder['build_workspace'](folder,mode)
        path=root/'a-controls'/(name+'.sh')
        script='#!/bin/bash\nset -eu\ncd /workspace/core\n'
        for file,marker in [('fim.py','def pack('),('modules.py','def compress(')]:
            body=(folder/'core'/file).read_text().split(marker,1)[1].split('\n',1)[1]
            script+=f"sed -i '/^{marker}/q' {file}\ncat >>{file} <<'PY'\n{body}\nPY\n"
        script+="g++ -O3 -shared -fPIC -x c++ - -o _ctrl.so <<'CPP'\n"
        script+=(folder/'core/ctrl_kernel.cpp').read_text()+'\nCPP\n'
        path.write_text(script)
        path.chmod(0o775)
