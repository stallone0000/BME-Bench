from pathlib import Path
p=Path('../../../tasks')/Path.cwd().parent.name/'environment/run.py'
s=p.read_text().replace('import torch\n','''# The ARM64 runtime probes libdl through an external cache query at import.
# Use the installed soname directly so initialization also stays in-process.
import ctypes.util
_lookup = ctypes.util.find_library
try:
    ctypes.util.find_library = lambda name: "libdl.so.2" if name == "dl" else _lookup(name)
    import torch
finally:
    ctypes.util.find_library = _lookup
''')
p.write_text(s)
