import subprocess,re,sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
s=s.replace('    # Mass-weighted','    # Both mode amplitudes are seeded by the measured scan. The second\n    # uses the slope of the first to allow different paths on reversal.\n    # Mass-weighted')
s=s.replace('shift.astype(\'f\')','shift.clip(-16,16).astype(\'f\')')
s=s.replace('        mixed = flux / np.mean(monitor[good])','        mixed = flux / np.mean(monitor[good])')
s=s.replace('    Gx, Gy, Gz, C, R = ctrl_grid_ranks.shape','    Gx, Gy, Gz, C, R = ctrl_grid_ranks.shape')
def fmt(m):
    code=subprocess.check_output([sys.argv[2],'format','--line-length','100','--stdin-filename','module.py','-'],input=m[2],text=True)
    return m[1]+code+'EOF'
p.write_text(re.sub("(cat << 'EOF' > [^\\n]+\\n)(.*?)^EOF",fmt,s,flags=re.M|re.S))
