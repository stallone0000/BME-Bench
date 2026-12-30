#!/bin/bash
set -eu
cd /workspace
cp /control/recovery.py .
sed -i 's/^        raise NotImplementedError$/        from recovery import extract\n        return extract(record)/' train_utils/data_loader.py
sed -i 's/^        raise NotImplementedError$/        from recovery import reconstruct\n        return reconstruct(measurements)/' train_utils/model_handler.py
