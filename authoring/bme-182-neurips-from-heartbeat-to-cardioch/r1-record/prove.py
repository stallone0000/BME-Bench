"""Check the two extracted operations against the pinned implementation."""
import ast
from pathlib import Path
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name

def methods(path, cls):
    node=next(f for f in ast.parse(path.read_text()).body if isinstance(f,ast.ClassDef) and f.name==cls)
    for f in node.body:
        if isinstance(f,ast.FunctionDef) and f.name in ('_delay_descriptor_wave_spec','_fourier_features'):
            if ast.get_docstring(f) is not None:
                f.body=f.body[1:]
            yield f.name, ast.dump(f)

expected=dict(methods(root/'upstream-repo/src/model/ecg_mesh_model.py','DelayWaveECGEncoderV4'))
actual=dict(methods(t/'environment/ecg_mesh_model.py','Encoder'))
assert len(expected)==2 and expected==actual
print('Identical executable syntax trees',*expected)
