from pathlib import Path
base=Path(__file__).resolve().parents[1]
source=(base.parents[1]/'tasks'/base.name/'solution/solve.sh').read_text()
def save(name,s):
    p=base/'a-controls'/name/'solve.sh'
    p.parent.mkdir(exist_ok=True)
    p.write_text(s)
    p.chmod(0o775)
def sub(s,start,end,replacement):
    return s[:s.index(start)]+replacement+s[s.index(end,s.index(start)):]
# Pairwise plate to register fingerprint plus joint inference on somatic reads.
strong=sub(source,'            z = post @ u','            score = external','''            # Marginal Gaussian profile matching to the signed block.
            fingerprint = cross(u[0],2+shrink)
''')
strong=sub(strong,'    def consensus','    span =','''    # Independent calibration by report with a length regression and
    # inverse-variance blend of bulk and control-based measurements.
    d = loss[1:,:,None]
''')
strong=sub(strong,'    fraction =','    mu =','''    fraction = .78*purity[1:,None,:,None] + .22*purity[0,None,:,None,None]
''')
strong=strong.replace('.079/fraction','.091/fraction')
save('strong_competent_baseline',strong)
static=sub(source,'    def consensus','    result = np.full_like','''    # Independent clinical decisions after linkage. Use direct quantitation
    # whenever available and length-adjusted predicted yield otherwise.
    span = (qc['length_bp'][:,None]-150)/70
    predicted = center[1:,:,None] - loss[1:,:,None]*span + qc['recovery'][:,None]
    measured = np.where(np.isfinite(qc['bulk']),qc['bulk'],predicted)
    sufficient = measured + np.log2(case['purity'][1:,:,None]) >= cut + .2
    value = np.where(sufficient[:,None] & (ids[:,None]>=0),p[:,:,:,None]-.67,-1)
''')
save('decoupled_or_static',static)
bypass=source.replace('cd /workspace','cd /workspace\ncp reranker.py standalone.py').replace('d\' reranker.py',"d' standalone.py").replace('>> reranker.py','>> standalone.py')
save('standalone_bypass',bypass+'''sed "s/from reranker import/from standalone import/" smoke.py | python3 -
''')
save('no_affinity',source.replace('permutations_of(1.7*fields) + dates','dates'))
