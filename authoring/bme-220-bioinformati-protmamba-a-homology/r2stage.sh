#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
T="$(realpath ../../tasks/$id)"
(cd "$T" && sha256sum --quiet -c "$OLDPWD/r2/frozen.sha256")
docker build -t bmebench-a-$id:dev "$T/environment" >r2/build.log 2>&1
