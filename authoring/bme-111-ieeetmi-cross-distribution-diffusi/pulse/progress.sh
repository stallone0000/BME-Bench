#!/bin/bash
for i in $(docker ps --filter ancestor=bmebench-a-bme-111-ieeetmi-cross-distribution-diffusi:dev -q); do
docker inspect --format '{{range .Mounts}}{{if eq .Destination "/logs"}}{{.Source}}{{end}}{{end}}' "$i" | sed 's|.*/pulse/||'
docker exec "$i" bash -c 'wc -l /tmp/*/progress; tail -1 /tmp/*/progress' 2>/dev/null
done
date; cat /proc/loadavg
