#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")/../..
a=$(realpath "$a")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
        -v "$a/calibration/r1:/bench:ro" -v "$t/solution:/solution:ro" -v "$a/validation:/tests:ro" "bmebench-a-$id:r1" \
        bash -ec 'bash /solution/solve.sh; sed -i "/^    def search(/,\$d" dataset/replay.py; cat /bench/diag >> dataset/replay.py; sed -i "/score,w = refit(ids/a\\        print(\x27initial\x27,score**.5)" dataset/replay.py; sed -i "/if score == before:/i\\            print(it,score**.5, [np.sqrt(((self.metric@r)*r).sum()).round(4) for r in np.split(np.einsum(\x27ti,tij->tj\x27,w,self.axes),self.cuts,axis=1)])" dataset/replay.py; sed -i "/score,tape = self.improve/a\\            print(restart,score**.5,flush=True)" dataset/replay.py; cd /tmp; sed "s/for i,c in enumerate(cases):/for i in (8,):\n    c=cases[i]/;s:Path(__file__).resolve().with_name(\x27bank.py\x27):Path(\x27/tests/bank.py\x27):;s/    except BaseException as exc:/    except BaseException as exc:\n        raise/" /tests/grade.py > bench.py; time python3 -I bench.py; grep forecast results.json'
