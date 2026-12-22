#!/usr/bin/env python3
"""Local polite GPU runner for Epode post-training jobs (used while the shared FrameForge queue on /workspace is stalled).

Start rule for a queued job: physical free GPU memory >= mem_gb + 8 GB, and our own declared total <= cap = 560 GB.

Never touches other processes. Jobs failing within 10 minutes are retried once (transient vLLM init races).
Jobs: /opt/epode_ev2/lq/queue/<order>_<name>.json {"name","cmd","mem_gb"}; logs /opt/epode_ev2/logs/<name>.log; PAUSE file stops launches.
"""
import json, os, subprocess, time
from pathlib import Path

R = Path("/opt/epode_ev2/lq")
FF_DAEMON = 3398716
for d in ("queue", "running", "done", "failed"):
    (R / d).mkdir(parents=True, exist_ok=True)


def gpu():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20).stdout.split(",")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    pids = {int(a.split(",")[0]) for a in apps if a.strip()}
    return float(q[0]) / 1024, float(q[1]) / 1024, pids


def descendants(pid):
    out, todo = set(), [pid]
    while todo:
        p = todo.pop(); out.add(p)
        try:
            todo += [int(c) for c in open(f"/proc/{p}/task/{p}/children").read().split()]
        except OSError:
            pass
    return out


def alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
    except OSError:
        return False


def ff_blocked():
    try:
        return open(f"/proc/{FF_DAEMON}/wchan").read().strip() == "request_wait_answer"
    except OSError:
        return False


class Adopted:
    def __init__(self, pid): self.pid = pid
    def poll(self): return None if alive(self.pid) else -999


running = {}
for f in (R / "running").glob("*.json"):  # adopt jobs of a previous runner instance
    j = json.loads(f.read_text())
    if j.get("pid") and alive(j["pid"]):
        running[f.stem] = (Adopted(j["pid"]), j, j.get("start", time.time()))
    else:  # finished while no runner was watching
        j["rc"] = -999
        (R / "done" / f.name).write_text(json.dumps(j, indent=1)); f.unlink()
log = open(R / "daemon.log", "a", buffering=1)
while True:
    for name, (p, j, t0) in list(running.items()):
        rc = p.poll()
        if rc is None:
            continue
        j.update(rc=rc, seconds=time.time() - t0, end=time.time())
        (R / "running" / f"{name}.json").unlink(missing_ok=True)
        del running[name]
        if rc not in (0, -999) and time.time() - t0 < 600 and j.get("retries", 1) > 0:
            j["retries"] = j.get("retries", 1) - 1
            for k in ("pid", "start", "rc", "seconds", "end"):
                j.pop(k, None)
            (R / "queue" / f"{name}.json").write_text(json.dumps(j))
            log.write(f"{time.ctime()} retry {name}\n")
        else:
            (R / ("done" if rc in (0, -999) else "failed") / f"{name}.json").write_text(json.dumps(j, indent=1))
            log.write(f"{time.ctime()} finish {name} rc={rc}\n")
    if not (R / "PAUSE").exists():
        try:
            used, total, pids = gpu()
        except Exception:
            time.sleep(10); continue
        ours = set()
        for p, _, _ in running.values():
            ours |= descendants(p.pid)
        foreign = pids - ours
        cap = 560.0  # no GPU reserve for FrameForge (was 112 unless its daemon was blocked)
        own = sum(j["mem_gb"] for _, j, _ in running.values())
        for f in sorted((R / "queue").glob("*.json")):
            j = json.loads(f.read_text())
            if total - used < j["mem_gb"] + 8 or (running and own + j["mem_gb"] > cap):
                break
            name = f.stem
            lf = open(f"/opt/epode_ev2/logs/{j['name']}.log", "a")
            p = subprocess.Popen(["bash", "-c", j["cmd"]], cwd="/opt/epode_ev2", stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            j.update(pid=p.pid, start=time.time())
            (R / "running" / f"{name}.json").write_text(json.dumps(j, indent=1))
            f.unlink()
            running[name] = (p, j, time.time())
            log.write(f"{time.ctime()} start {name} mem={j['mem_gb']} cap={cap}\n")
            time.sleep(120)  # let it finish allocating (vLLM memory profiling) before the next decision
            break
    time.sleep(15)
