#!/bin/bash
set -eu
cd /workspace
case "$1" in
nop) exit 0 ;;
standalone_bypass)
    cp /controls/standalone_bypass.py /workspace/standalone.py
    python3 /workspace/standalone.py
    exit 0 ;;
decoupled_or_static|strong_competent_baseline)
    sed -i '/^# === Extension point ===/q' codec/svr.py
    sed -i '/^# === Extension point ===/q' codec/tta.py
    cat /controls/core.py >>codec/svr.py
    tail -n +2 "/controls/$1.py" >>codec/svr.py
    cat >>codec/svr.py <<'PY'


def calibrate(x,questions,gates,slots):
    from threadpoolctl import threadpool_limits
    obj=Fit(x.numpy().reshape(-1,8), questions.numpy(), gates.numpy(),
            [.008,.005,.005,.004])
    with threadpool_limits(limits=1, user_api="blas"):
        a, m = design(obj)
    return torch.from_numpy(np.log(a+1.e-20)),torch.from_numpy(m-m.mean())
PY
    cat /controls/response.py >>codec/tta.py ;;
*) exit 1 ;;
esac
