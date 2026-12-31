import numpy as np
def run_single(target, weights):
    predicted_answer = target["prediction"]
    correct_answer = target["answer"]
    correct = (predicted_answer[:, :, None, :] == correct_answer[:, None, :, :]).astype(int)
    tool_used = target["edges"].sum(axis=-2) > 0
    output = {}
    def rate(n,d):
        return np.divide(n,d,out=np.zeros_like(n, dtype=float),where=d>0)
    for high in (True,False):
        groups = (target["group"]==high).astype(float)
        w = weights @ groups
        hits = np.einsum('bijq,bij,bjg->bigq',correct,weights,groups)
        calls = np.einsum('big,biqst->bgst',w,target["edges"])
        exposed = np.einsum('big,biqt->bgt',w,tool_used)
        count = 5*w.sum(1)
        values = dict(
            outcome=rate(hits.sum((1,3)),count),
            exposure=rate(np.einsum('bigq,biqt->bgt',hits,tool_used)+.5,exposed+1),
            routing=rate(calls+.25,calls.sum(-1,keepdims=True)+1.5),
            language=rate(np.einsum('big,biqf->bgf',w,target["words"]),count[...,None]))
        if high:
            output = values
        else:
            for key in values:
                output[key] -= values[key]
    for key in ("language","outcome"):
        output[key] = abs(output[key])
    return output
