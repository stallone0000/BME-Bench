import hashlib
from pathlib import Path
p=Path('verify.py')
s=p.read_text().replace('    NANOPORE_REGIMES,','    NANOPORE_REGIMES, COUNT, balanced_paths,')
s=s.replace('9cdb792883f9354bf1cbc193767a7556ad1e1f1df67845455160ff6c24060dcd',hashlib.sha256(Path('../environment/pipeline.py').read_bytes()).hexdigest())
s=s[:s.index('    def window_block_errors')] + '''    def window_block_errors(Z_ref, ids):
        # Reconstruct the stopped replay independently from the raw traces.
        n, _, h, _ = Z_ref.shape
        stop = Z_ref.copy()
        locked = np.zeros(n, dtype=bool)
        for j in range(1,h):
            stop[locked,:,j] = stop[locked,:,j-1]
            locked |= Z_ref[:,2,j-1,1] > 0
        terms = []
        for data in (Z_ref,stop):
            center = data.mean(axis=0)
            scale = np.maximum(.15,data.std(axis=0))
            for m in (1,2,3):
                keep = ids[:m*len(ids)//3]
                bias = (data[keep].mean(axis=0)-center)/scale
                terms.append(m*np.mean(bias**2,axis=(1,2)))
        return np.sqrt(np.mean(terms,axis=0))


def coverage(paths, ids):
    r = paths.shape[1]
    batches = paths[ids].reshape(3,r,r)
    return all(np.array_equal(np.sort(layer[:,col]),np.arange(r))
               for layer in batches for col in (0,-1))


''' + s[s.index('def validate_ids'):]
s=s.replace('np.sort(ids1)','ids1').replace('np.sort(ids2)','ids2').replace('np.sort(ids).tolist()', 'ids.tolist()')
s=s.replace('        # Keep two windows','''        # Exercise small regular panels, including repeated endpoint pairs.
        rng = np.random.default_rng(225)
        for r,d in [(2,4),(7,6),(32,8)]:
            xx,pp = tiles["x13"],tiles["p13"]
            cols = pp[:,0]<50
            paths = balanced_paths(rng,r,d)
            ds = np.unique([1,r//2,r-1])
            args = (xx[:r,cols],pp[cols],paths,ds)
            for arr in args:
                arr.setflags(write=False)
            try:
                g,c = oracle.decode_window(*args)
                z = oracle.compute_Z(g,c,ds)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    outputs = pipeline.evaluate(*args,3*r)
                ok,msg = validate_window_outputs(*outputs,g,c,z,len(paths),3*r)
                if ok and not coverage(paths,outputs[-1]):
                    ok,msg = False,"unbalanced retention"
                record("retention_invariants",f"balanced_R{r}",ok and not buf.getvalue(),msg)
            except Exception as exc:
                record("retention_invariants",f"balanced_R{r}",False,str(exc))
        # Keep two windows''')
s=s.replace('panel[100]', 'panel[COUNT]').replace('        for item in panel:', '''        unbalanced = [0]*n_regimes
        digest = hashlib.sha256()
        for item in panel:''')
s=s.replace('                    # Score independently','''                    digest.update(np.ascontiguousarray(ids_c,dtype="<i8").tobytes())
                    if not coverage(paths,ids_c):
                        unbalanced[r_idx] += 1
                    # Score independently''')
s=s.replace('            ok_ex =','''            record("retention_invariants", rname, unbalanced[r_idx]==0 and exact_fail_by_regime[r_idx]==0,
                   f"{unbalanced[r_idx]} unbalanced, {exact_fail_by_regime[r_idx]} invalid of {COUNT}")
            ok_ex =''').replace('20/20 exact','{COUNT}/{COUNT} exact').replace('}/20 failed','}/{COUNT} failed')
s=s.replace('        # Family 6:', '''        record("determinism_and_statelessness","ordered_panel_digest",True,digest.hexdigest())
        # Family 6:''')
s=s.replace('10-regime x 20-window','multi-regime').replace('all 200','all').replace('10 regimes','all regimes').replace('10 cases covering all windows','one case per regime')
p.write_text(s)
