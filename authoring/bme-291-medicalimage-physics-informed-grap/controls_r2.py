from pathlib import Path
import shutil
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
solution=T/'solution'
s=(solution/'reconstruct.py').read_text()
for name in ['strong_competent_baseline','decoupled_or_static','standalone_bypass']:
 path=A/'a-controls'/name
 path.mkdir(exist_ok=True)
 shutil.copy(solution/'background.py',path)
 entry=(solution/'solve.sh').read_text()
 if name=='strong_competent_baseline':
    # Smooth global spectral field with all slab calibration degrees of freedom.
    code=s[:s.index('    # Short-scale')]+s[s.index('    blocks, maps'):]
    code=code[:code.index('        if pulse:')]+code[code.index('        blocks.append(mode)'):]
    code=code.replace('p = len(scales)','scales = list(scales)\n        if pulse:\n            scales = [max(q,pulse*r) for q,r in zip(scales,[1,1,1,.7,.55,.42])]\n        p = len(scales)')
    code=code.replace('Legendre','Legendre')
 elif name=='decoupled_or_static':
    # Static frame registration, independent recovery of the remaining slab parameters.
    code=s.replace('[-.095,.095],[-.095,.095]', '[0.],[0.]').replace('A,Ax,Ay = [d.axes@mat for mat in rotation(alpha,beta)]','A = np.broadcast_to(d.axes,(K,3,3))')
    code=code[:code.index('            J[...,-4]')]+'''            J[...,-4:] = 0
'''+code[code.index('            C = (1j'):]
 else:
    # Place a complete implementation in main, replacing the pipeline import.
    code=s
    entry=entry.replace('cat "$src/reconstruct.py" >> transforms/fem.py',"""sed -i '/^    from transforms.fem import reconstruct$/d' main.py
cat "$src/reconstruct.py" >> main.py""")
 (path/'reconstruct.py').write_text(code)
 (path/'install.sh').write_text(entry)
 (path/'install.sh').chmod(0o755)
