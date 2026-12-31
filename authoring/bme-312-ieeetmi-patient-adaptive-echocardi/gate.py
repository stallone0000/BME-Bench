"""Private Role A mechanical gate, run in the built image."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import evaluate

def main():
    result = dict(key=int(sys.argv[1]), reward=0.0)
    try:
        for name,h in json.loads(Path('/private/fixed.json').read_text()).items():
            evaluate.require(hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,'scanner changed')
        limits = np.array(json.loads(Path('/private/limits.json').read_text()))
        from boundary import check
        import time
        start = time.monotonic()
        with evaluate.threadpool_limits(1):
            check(result['key'])
        print('edges ok')
        regimes, pooled = evaluate.run(result['key'])
        print('total_seconds',time.monotonic()-start)
        evaluate.require(np.isfinite(regimes).all() and np.isfinite(pooled).all(),'finite losses')
        ex = regimes>limits[1]
        failed = np.nonzero(pooled>limits[0])[0]
        result.update(regimes=regimes.tolist(), pooled=pooled.tolist(), failed=failed.tolist(),
                      regime_failures=ex.sum(axis=1).tolist(),
                      reward=float(not ex.any() and not len(failed)),
                      trace=evaluate.trace.hexdigest())
    except Exception as error:
        result.update(error=repr(error))
    print(json.dumps(result,allow_nan=False))
    
if __name__=='__main__':
    main()
