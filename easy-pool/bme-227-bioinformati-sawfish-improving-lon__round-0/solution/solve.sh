#!/bin/sh
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^\/\/ BEGIN EXTENSION/,$!b; /^\/\/ BEGIN EXTENSION/b; d' src/graph.cpp
cat "$here/model.inc" "$here/resolve.inc" >> src/graph.cpp
