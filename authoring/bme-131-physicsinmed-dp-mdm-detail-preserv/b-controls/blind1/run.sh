#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
a=authoring/$id
b=$a/b-controls/blind1
mode=$1
docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/tasks/$id/tests:/src:ro" -v "$PWD/$b:/private:ro" -v "$PWD/$a/a-controls/r0_winner:/winner:ro" bmebench-b-$id:verify bash -ec '
cp -r /src /tests
case "$1" in
 archived) cp /winner/{sampling,SAKE}.py . ;;
 standalone) cp /private/standalone.py engine.py; python3 -m py_compile engine.py ;;
 naive|strong) for f in sampling SAKE; do sed -i "/^# Editable implementation below/q" $f.py; cat /private/$1-$f.inc >> $f.py; done ;;
 malformed) sed -i "s/return image$/return image[0]/" sampling.py ;;
 crash) echo "raise RuntimeError()" >>sampling.py ;;
 nan) sed -i "s/return image$/return image*np.nan/" sampling.py ;;
esac
/tests/test.sh >&2
cat /logs/verifier/results.json
' _ "$mode" >$b/$mode.json 2>$b/$mode.log
