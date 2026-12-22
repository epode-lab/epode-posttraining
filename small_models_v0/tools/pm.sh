#!/bin/bash
exec ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -p <PORT> root@<POD_IP> "$@"
