#!/bin/bash
set -eu
bash /solution/solve.sh
dir=$(dirname "$0")
g++ -O3 -std=c++17 -shared -fPIC "$dir/transport.cpp" -o transport.so
sed -i "/^import ctypes/,$ d" v_optimizer.py
cat "$dir/compress.py" >>v_optimizer.py
cat >>v_optimizer.py <<'PY'

def initial(mask,mass,centroid):
    # Find a low distortion transport vertex, favoring likely cells.
    # Then optimize all representative choices, splits and cohort
    # capacity with the full serial likelihood, preserving this coupling.
    from scipy.optimize import linprog
    row=np.eye(8)[np.arange(32)//4]
    col=np.eye(4)[np.arange(32)%4]
    constraints=np.column_stack([row,col]).T
    costs=centroid*.04-np.log(mass.clip(1.e-16))
    result=linprog(costs,A_eq=constraints,b_eq=constraints@mass,
                   bounds=np.column_stack([np.zeros(32),mask*1.]),
                   method='highs-ds',options={'primal_feasibility_tolerance':1e-9})
    assert result.success
    return result.x,True
PY
