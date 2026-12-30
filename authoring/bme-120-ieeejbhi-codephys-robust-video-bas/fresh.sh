mkdir -p "$a/revised/$1/fixed"
for f in "$t"/tests/{grade.py,worker.py,test.sh,fixed/*}; do cp -f "$f" "$a/revised/$1/${f#$t/tests/}"; done
sed "s/91371+/$2+/" "$t/tests/phantom.py" > "$a/revised/$1/phantom.py"
