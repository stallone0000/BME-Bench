set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
cd "$(dirname "$(dirname "$a")")/tasks/$id"
dir=$a/r2/$1
mkdir -p "$dir"
sha256sum instruction.md task.toml environment/* solution/* tests/* > "$dir/frozen.sha256"
docker build -t bmebench-a-$id:r2 environment >"$dir/build.log" 2>&1
cp -r tests "$dir/validation"
seed=$(python3 -c 'import secrets;print(secrets.randbelow(10**9)+1000000000)')
echo "$seed" >"$dir/fresh.seed"
sed -i "s/714592031/$seed/g" "$dir"/validation/{sim,verify}.py
