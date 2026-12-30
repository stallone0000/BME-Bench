#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/independent
image=bmebench-b-$id:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
for kind in bypass static competent prior-winning strong; do
 mkdir -p "$kind/logs" "$kind/code"
 cp "$t"/environment/*.py "$kind/code/"
 case "$kind" in
 bypass) cat > "$kind/code/evaluation_hook.py" <<'PY'
import numpy as np
def _track_volume_single_direction(model,frames,spacing,blur):
    return np.asarray([[i,z,x-w/2,y-h/2,x+w/2,y+h/2] for z,_,rows in frames for i,(x,y,w,h,s) in enumerate(rows,1) if s>.5]).reshape(-1,6)
PY
 python3 -c "compile(open('$kind/code/evaluation_hook.py').read(),'bypass','exec')" ;;
 static) sed -i '/# === EDIT BELOW ===/q' "$kind/code/evaluation_hook.py"
 cat >>"$kind/code/evaluation_hook.py" <<'PY'
def associate(old,rows,affinity,spacing):
    a=np.full(len(rows),-2)
    for i in np.argsort(-rows[:,4]):
        x,y,X,Y,s=rows[i]
        if i>=len(old) and s>.65 and 0<=x<X<=144 and 0<=y<Y<=120:
            if old and np.linalg.norm(rows[i,:4]-old[0][-1,1:5])<10: a[i]=0
            else: a[i]=-1
            break
    return a
def finish(history,spacing,series):
    if len(history)>=3: return history[:,1:5]
PY
 ;;
 *) source=$kind
 if [ "$kind" = strong ]; then source=competent; fi
 for m in decoder evaluation_hook; do
   sed -i '/# === EDIT BELOW ===/q' "$kind/code/$m.py"
   sed '1,/# === EDIT BELOW ===/d' "../$source/$m.py" >> "$kind/code/$m.py"
 done
 if [ "$kind" = strong ]; then
   sed -i '/^def finish/,$d' strong/code/evaluation_hook.py
   cat ../../b-controls/independent/smooth.py >> strong/code/evaluation_hook.py
 fi ;;
 esac
 docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/$kind/code:/workspace:ro" -v "$PWD/$kind/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
 echo "$kind"
 tail -7 "$kind/logs/verifier/results.json"
done
