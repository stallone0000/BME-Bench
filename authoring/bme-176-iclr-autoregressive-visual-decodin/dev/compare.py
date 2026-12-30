import sys, importlib.util
import verify
import inverse, numpy as np, time
spec=importlib.util.spec_from_file_location("old","/devwork/first_gate/inverse.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
for data in list(verify.stream(dict(verify.build_six_regime_configs()[0],N=193)))[:2]:
    def test(fun):
        t=time.perf_counter()
        res=fun(data)
        print(fun.__module__,data['seen'],time.perf_counter()-t,flush=True)
        return res
    a,b=test(old.infer),test(inverse.infer)
    for x,y in zip(a,b):
        print(np.max(abs(x-y)))
        np.testing.assert_allclose(x,y,rtol=0.,atol=1e-10)
