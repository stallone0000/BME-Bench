from pathlib import Path
import ast,hashlib
for n in ['DataPath.py','run_parameter_images.py','hsi.py','imaging.py','process.py','frozen.bin']:
    data=Path(n).read_bytes()
    if n in ['DataPath.py','run_parameter_images.py']:
        t=ast.parse(data)
        for node in ast.walk(t):
            if isinstance(node,ast.FunctionDef) and node.name in ('estimate_gain','recover'):
                node.body=[]
        data=ast.dump(t).encode()
    print(hashlib.sha256(data).hexdigest(),n)
