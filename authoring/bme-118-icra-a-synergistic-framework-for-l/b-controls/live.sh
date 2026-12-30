id=bme-118-icra-a-synergistic-framework-for-l
for c in $(docker ps -q --filter ancestor=bmebench-b-$id:verify); do
  cores=$(docker inspect -f '{{.HostConfig.CpusetCpus}}' "$c")
  test -n "$cores" || continue
  docker inspect -f '{{index .Args 3}} {{.HostConfig.CpusetCpus}}' "$c"
  docker exec "$c" cat /logs/verifier/results.json |python3 table.py /dev/stdin
done
