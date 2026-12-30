#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B -c 'from check_results import archive_check; archive_check()'
