#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
docker run -i --rm --network none --memory 3g --cpus 2 -v "$PWD/tasks/$id/tests:/input:ro" bmebench-b-$id:verify bash -es <<'EOF'
cp -r /input /tests
cp SAKE.py /tmp/clean
for fault in "raise RuntimeError('crash')" "Receiver.update=lambda self,gen,*a:(np.zeros((len(self.scan['nav']),3)),np.full(gen.shape,np.nan))" "Receiver.update=lambda self,gen,*a:(np.zeros((len(self.scan['nav']),3)),np.ones(gen.shape)*1.01)" "print('unexpected')" ; do
    cp /tmp/clean SAKE.py
    echo "$fault" >> SAKE.py
    bash /tests/test.sh
    grep -q '^0.0$' /logs/verifier/reward.txt
    grep error /logs/verifier/results.json
done
echo '# modified' >> engine.py
bash /tests/test.sh
grep error /logs/verifier/results.json
EOF
