#!/bin/bash
set -eu
cd /workspace
cp /control/recovery.py .
sed -i 's/^        raise NotImplementedError$/        from recovery import separate\n        return tuple(separate(record,k,True) for k in ("e","r"))/' train_utils/data_loader.py
sed -i 's/^        raise NotImplementedError$/        from recovery import solve\n        return solve(measurements)/' train_utils/model_handler.py
