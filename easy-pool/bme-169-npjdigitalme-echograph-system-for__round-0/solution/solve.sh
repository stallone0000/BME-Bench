#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
cp "$here"/decoder.py .
cat "$here"/audit.py >> rewards.py
sed -i 's/raise NotImplementedError("implement the audit counts")/return audit(hypothesis_annotation_list, reference_annotation_list)/' rewards.py
sed -i '/raise NotImplementedError("implement report decoding")/c\        from decoder import compress\n        return compress(report)' relation.py
