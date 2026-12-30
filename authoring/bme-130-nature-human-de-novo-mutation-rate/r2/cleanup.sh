#!/bin/bash
set -eu
r=$(dirname "$(realpath "$0")")
for h in $(awk '/writing image sha256:/ {print $4}' "$r"/{*build,*/build}.log | sort -u) sha256:7793361006b6a7a31199030abed327f24d10b591d51b8e10fb4ae3347a6836ac; do
    if [[ $(docker image inspect --format '{{.RepoTags}}' "$h" 2>/dev/null) == '[]' ]]; then
        docker rmi "$h" || true
    fi
done
docker rmi -f bmebench-a-bme-130-nature-human-de-novo-mutation-rate:r2 || true
