set -eu
cp /controls/strong.py /workspace/standalone.py
python3 - <<'PY'
from standalone import postprocess_relations
import pandas as pd
df=pd.DataFrame(dict(batch=[0,0],section=[0,1],audit=[1,-1],edge=[0,0],block=[0,0],
                     e1_type='foodRelated',e2_type='proteinEnzyme', **{f'r{i}':[1,1] for i in range(5)}))
postprocess_relations(df).to_csv('standalone_results.csv', index=False)
PY
