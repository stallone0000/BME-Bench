#!/bin/bash
set -eu
cd "$(dirname "$0")"
src=../../tasks/${PWD##*/}/solution
c=a-controls/standalone_bypass
mkdir -p "$c"
cp "$src/kernel.cpp" "$c"
sed '/^    from .utils import tokenizer/,/^    return np.array(t, np.int64)/{ 
/^    from .utils import tokenizer/r bypass.inc
d
}' "$src/solve.sh" > "$c/solve.sh"
echo 'cd /workspace && python3 smoke.py' >> "$c/solve.sh"
c=a-controls/integer_only
cp "$src/solve.sh" "$c"
sed '/if((a==1/i\                if(a==1 || b==1) continue;' "$src/kernel.cpp" > "$c/kernel.cpp"
