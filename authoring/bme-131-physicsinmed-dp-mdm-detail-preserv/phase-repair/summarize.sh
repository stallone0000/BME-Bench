#!/bin/bash
cd "$(dirname "$0")"
docker run --rm --network none -v "$PWD:/a:ro" -w /a bmebench-a-bme-131-physicsinmed-dp-mdm-detail-preserv:dev python3 stats.py "$@"
