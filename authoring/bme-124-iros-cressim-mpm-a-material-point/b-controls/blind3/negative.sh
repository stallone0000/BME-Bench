#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/../../../../tasks/$id/tests:/tests:ro" "bmebench-b-$id:verify" bash -ec '
mkdir -p /logs/verifier /tmp/unit/jail
cd /tmp/unit
sed "/^try: grade()/,\$d" /tests/grade.py > unit.py
cat >>unit.py <<PY
for arg in ["nan","sig","alloc","overflow","shape"]:
    try:
        replay({"replay":arg,"mid":[1,1]},[])
    except ValueError as e:
        print(arg,str(e))
    else: raise AssertionError(arg)
PY
echo "#include <cstdio>
#include <cstdlib>
int main(){switch(getchar()){
case 110:puts(\"nan 1\");break;
case 115:if(getchar()==105)abort();else puts(\"1\");break;
case 97:if(!malloc(1024UL<<20))return 5;puts(\"1 1\");break;
case 111:for(int i=0;i<3000000;i++)putchar(32);puts(\"1 1\");break;
}}" >probe.cpp
g++ -static probe.cpp -o jail/bench
python3 -I unit.py /tmp/unit'
