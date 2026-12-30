set -eu
id=bme-102-miccai-fusion-e2pulse-a-multimodal
b=$PWD/authoring/$id/b-controls
for expr in 'np.zeros((960,1))' 'np.full(960,np.nan)' 'np.ones(960,dtype=complex)'; do
 docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/tasks/$id/tests:/hidden:ro" blind102 bash -ec '
 cp -r /hidden /tests
 sed -i "s/raise NotImplementedError/return record/" train_utils/data_loader.py
 sed -i "s/raise NotImplementedError/import numpy as np; return $1,np.zeros(960),np.zeros(5)/" train_utils/model_handler.py
 bash /tests/test.sh
 grep -Fx 0.0 /logs/verifier/reward.txt' _ "$expr"
done
