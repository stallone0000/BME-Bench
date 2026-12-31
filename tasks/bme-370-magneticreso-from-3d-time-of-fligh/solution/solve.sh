#!/bin/bash
set -eu
src=$(dirname "$(realpath "$0")")
cp "$src"/{data,model}.py /workspace/
