#!/bin/bash
id=$(basename "$PWD")
for c in $(docker ps -q --filter ancestor=bmebench-a-$id:dev); do
  docker inspect -f '{{range .Mounts}}{{if eq .Destination "/tests"}}{{.Source}}{{end}}{{end}}' "$c" | awk -F/ '{print $(NF-1)}'
  docker exec "$c" sh -c "cat /tmp/tmp.*/state" | python3 -c 'import json,sys,math
d=json.load(sys.stdin);rows=[]
for j,row in enumerate(open(sys.argv[1])):
 m=d[2*j:2*j+2]
 if len(m)<2:break
 for k,t in enumerate(row.split()[1:]):
  rows.append((round(100*(1-math.hypot(*(x["errors"][k] for x in m))/math.sqrt(2)/float(t)),2),j+1,k))
print(len(d),sorted(rows)[:4])' "$t/tests/ceilings"
done
