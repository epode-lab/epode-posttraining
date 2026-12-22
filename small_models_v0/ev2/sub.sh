#!/bin/bash
# Submit a GPU job to the shared FrameForge queue (lower priority than FrameForge's own jobs).
# usage: sub.sh NAME MEM_GB PRIO "command"     (output goes to local /opt/epode_ev2/logs/NAME.log, not the FUSE log dir)
name=$1; mem=$2; prio=$3; cmd=$4
mkdir -p /opt/epode_ev2/logs
full="cd /opt/epode_ev2 && ( $cmd ) > /opt/epode_ev2/logs/$name.log 2>&1"
cd /root/ff && timeout 90 /opt/frameforge-venv/bin/python -c "import sys; sys.path.insert(0,'/root/ff'); from frameforge.gpuq import submit; print(submit(sys.argv[1], name=sys.argv[2], mem_gb=float(sys.argv[3]), prio=int(sys.argv[4]), cwd='/opt/epode_ev2'))" "$full" "epode_$name" "$mem" "$prio"
