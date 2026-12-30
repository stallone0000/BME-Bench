#!/bin/bash
set -eu
id=bme-139-miccai-distilling-temporal-coheren
base=$PWD/tasks/$id
here=$PWD/authoring/$id/b-controls
for name in "$@"; do
 dir=$here/$name
 mkdir -p "$dir/logs"
 cp -r "$base/environment/src" "$dir/"
 case $name in
   standalone-bypass)
    cp "$here/strong_flow.py" "$dir/src/utils/ultrasound_flow.py"
    cp "$here/strong_train.py" "$dir/src/train.py"
    echo 'import numpy as np
import cv2
from scipy.special import expit
def calibrate(images,teacher,flipped,features):
    shifts=np.array([cv2.phaseCorrelate(a,b)[0] for a,b in zip(images,images[1:])],dtype="f")
    return np.broadcast_to(shifts[:,:,None,None],(len(images)-1,2,*images.shape[1:])),expit(teacher)' > "$dir/src/pipeline.py";;
   static)
    echo 'import numpy as np
def register(images): return np.zeros((len(images)-1,2,*images.shape[1:]),dtype="f")' > "$dir/src/utils/ultrasound_flow.py"
    echo 'from scipy.special import expit
def repair(images,teacher,restored,features,flow): return expit(.5*(teacher+restored))' > "$dir/src/train.py";;
   invalid)
    cp "$here/strong_flow.py" "$dir/src/utils/ultrasound_flow.py"
    echo "import numpy as np
def repair(images,*args): return np.full_like(images,np.nan)" > "$dir/src/train.py";;
   crash)
    cp "$here/strong_flow.py" "$dir/src/utils/ultrasound_flow.py"
    echo "def repair(*args): raise RuntimeError()" > "$dir/src/train.py";;
   oracle)
    sed -i "/^def register(/,\$d" "$dir/src/utils/ultrasound_flow.py"
    cat "$base/solution/registration.py" >> "$dir/src/utils/ultrasound_flow.py"
    cp "$base/solution/repair.py" "$dir/src/train.py";;
   strong)
    cp "$here/strong_flow.py" "$dir/src/utils/ultrasound_flow.py"
    cp "$here/strong_train.py" "$dir/src/train.py";;
 esac
 docker run --rm --network none --cpus 2 --memory 4g -v "$base/tests:/tests:ro" -v "$dir/src:/workspace/src:ro" -v "$dir/logs:/logs/verifier" bmebench-b-$id:verify /tests/test.sh
 cat "$dir/logs/reward.txt"
done
