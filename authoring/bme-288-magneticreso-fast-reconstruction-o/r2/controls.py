from pathlib import Path
a=Path(__file__).resolve().parents[1]
p=a/'a-controls'
s=(a.parents[1]/'tasks'/a.name/'solution/solve.sh').read_text()
# Robust independent shot fits. Two unaliased echoes, robust affine
# differential phase calibration, full spatiotemporal kernel covariance.
strong=s[:s.index('        # Remove scan-common')]+'''        lin = full[:,:3]
        navfield = coef@full.T
        return self.unfold(navfield,phi,lin,spatial)

'''+s[s.index('    def unfold'):]
strong=strong[:strong.index('        # Jointly fit')]+strong[strong.index('        self.gain'):]
(p/'strong_competent_baseline').write_text(strong)
# Navigator nominal field and independent channel estimation.
dec=strong[:strong.index('        tau =')]+strong[strong.index('        model = np.stack'):]
dec=dec[:dec.index('        # Infer the transient')]+'''        self.gain = gains[:,0,0]
        return np.clip(navfield.reshape(nt,n,n),-65,65)
'''+dec[dec.index('\nPY\nsed -i'):]
(p/'decoupled_or_static').write_text(dec)
# A complete estimator and reconstruction weights attached to a separate
# function instead of the required entry point.
(p/'standalone_bypass').write_text(s+'''
mv datasets.py separate.py
sed -i 's/from datasets import/from separate import/' grogify.py
cp /controls/nominal.py datasets.py
''')
(p/'uncorrelated_readout').write_text(s.replace("scan['beta'][l]**","0j**"))
# Change the relative cost of propagated noise while retaining the hard cap.
for name,factor in [('low_ridge',.15),('high_ridge',7.)]:
    (p/name).write_text(s.replace("ridge = .00045+scan['sigma']**2/var",f"ridge = {factor}*(.00045+scan['sigma']**2/var)"))
