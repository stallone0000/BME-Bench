#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")/.." && pwd)"
t="$(dirname "$(dirname "$a")")/tasks/${a##*/}"
exec env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
 harbor run -e docker -p "$t" -a oracle --jobs-dir "$a/repair/harbor" --job-name "${1:-oracle}"
