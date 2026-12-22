#!/bin/bash
# usage: lqsub.sh NAME MEM_GB "command"   (queue order = submission time)
mkdir -p /opt/epode_ev2/lq/queue
f=/opt/epode_ev2/lq/queue/$(date +%s%N | cut -c1-13)_$1.json
python3 -c "import json,sys; json.dump(dict(name=sys.argv[1], mem_gb=float(sys.argv[2]), cmd=sys.argv[3]), open(sys.argv[4],'w'))" "$1" "$2" "$3" "$f" && echo queued $f
