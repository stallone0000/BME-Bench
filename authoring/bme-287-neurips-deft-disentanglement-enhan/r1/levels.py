from pathlib import Path
import sys
p=Path(sys.argv[1])/'tests/phantom_b.py'
s=p.read_text().replace('    profile = hardware.uniform(-.19,.19,(4,2))','''    # Counterbalance filter levels within each band to keep calibration
    # difficulty comparable across independent instrument programs.
    levels = np.array([-.16,-.07,.07,.16])
    profile = np.stack([hardware.permutation(levels) for _ in range(2)],axis=1)
    profile += hardware.uniform(-.03,.03,(4,2))''')
s=s.replace('    fault_cluster_prob: float\n\n\n','    fault_cluster_prob: float\n')
p.write_text(s)
