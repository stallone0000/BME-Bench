#!/bin/bash
set -eu
cd "$(dirname "$0")"
T="../../tasks/${PWD##*/}"
emit(){
    echo '#!/bin/bash'
    echo 'set -eu'
    echo 'cd /workspace/core'
    echo "sed -i '/^def pack(/q' fim.py"
    echo "cat >>fim.py <<'PY'"
    cat pack.inc
    echo PY
    echo "sed -i '/^def compress(/q' modules.py"
    echo "cat >>modules.py <<'PY'"
    if [[ $1 = kernel ]]; then sed -e "/^    weights = /d" -e "s/codes = quantize(stream, weights)/codes = balance(stream, read, end)/" encode.inc; else cat encode.inc; fi
    if [[ $1 = static ]];then
        cat static.inc
        echo PY
    else
        if [[ $1 = kernel ]]; then cat adapt.inc weighted.inc; else cat native.inc; fi
        echo PY
        echo "g++ -O3 -std=c++17 -fPIC -shared -x c++ -o kernel.so - <<'CPP'"
        cat "$1.cpp"
        echo CPP
    fi
}
emit kernel >$T/solution/solve.sh
emit static >a-controls/decoupled_or_static.sh
if test -s baseline.cpp;then emit baseline >a-controls/strong_competent_baseline.sh;fi
chmod +x $T/solution/solve.sh a-controls/*.sh
{
    echo '#!/bin/bash'
    echo 'set -eu'
    echo 'cd /workspace'
    echo 'mkdir -p standalone'
    echo 'touch standalone/__init__.py'
    echo "cat >standalone/fim.py <<'PY'"
    echo 'import numpy as np'
    echo 'def pack(rows, spans):'
    cat bypass.inc
    echo PY
    echo 'cp core/modules.py standalone/modules.py'
    emit kernel |sed -n '/^sed -i .*def compress/,$p' |sed 's/modules.py/standalone\/modules.py/g;s/-o kernel.so/-o standalone\/kernel.so/'
    echo "sed 's/from core/from standalone/g' smoke.py |python3"
} >a-controls/standalone_bypass.sh
chmod +x a-controls/standalone_bypass.sh
