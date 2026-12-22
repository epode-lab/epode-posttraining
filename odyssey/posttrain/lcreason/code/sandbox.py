#!/usr/bin/env python3
"""sandbox.py: run a generated project in `python -I` subprocesses and return the value of a query.

Server keeps one isolated interpreter alive; every job is evaluated in a forked child of it (clean state, a few milliseconds), with a time
limit and an audit hook that forbids sockets, subprocesses and writing files. Two servers have different string-hash seeds, so an answer that
depends on set order or on object addresses differs between them and is rejected. run_fresh() does the same job in a new interpreter.
Needs os.fork (macOS, Linux). The code run here is our own generated code; this is not a security boundary for hostile code."""
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile

DRIVER = r'''
import sys, os, json, signal, io
sys.dont_write_bytecode = True
import dataclasses, collections, functools, itertools, math, re, string, textwrap, typing, enum, statistics, operator, datetime, traceback, contextlib
def canon(v):
    if isinstance(v, str): return v
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v): return ", ".join(v)
    return repr(v)
def hook(event, args):
    if event.startswith(("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.remove", "os.rename", "os.mkdir", "shutil.")):
        raise RuntimeError("forbidden: " + event)
    if event == "open" and ((isinstance(args[1], str) and set(args[1]) & set("wax+")) or (args[2] or 0) & (os.O_WRONLY | os.O_RDWR)):
        raise RuntimeError("forbidden: write")
def job(j):
    root = os.path.realpath(j["root"]); sys.path.insert(0, root); trace = []; names = set(j.get("trace") or ()); err = None
    def prof(frame, event, arg):
        if event not in ("call", "return"): return
        c = frame.f_code
        if c.co_name not in names or not c.co_filename.startswith(root) or len(trace) >= 200: return
        rel = os.path.relpath(c.co_filename, root)
        if event == "call":
            a = {k: repr(frame.f_locals.get(k)) for k in c.co_varnames[:c.co_argcount] if k not in ("self", "cls")}
            trace.append(["call", rel, c.co_name, a])
        else: trace.append(["return", rel, c.co_name, canon(arg)])
    sys.addaudithook(hook); signal.alarm(j["timeout"]); buf = io.StringIO(); ns = {}; res = {"ok": True}
    with contextlib.redirect_stdout(buf):
        for line in j["setup"]: exec(line, ns)
        if names: sys.setprofile(prof)
        try: v = eval(j["expr"], ns)
        except Exception as e:
            sys.setprofile(None)
            if j["mode"] not in ("raises", "exception"): raise
            tb = e.__traceback__
            while tb.tb_next: tb = tb.tb_next
            v = tb.tb_frame.f_code.co_name if j["mode"] == "raises" else type(e).__name__
        else:
            if j["mode"] in ("raises", "exception"): v = "<no exception>"
        finally: sys.setprofile(None)
        out = buf.getvalue()
        res["value"] = out.rstrip("\n") if j["mode"] == "print" else canon(v)
        res["probes"] = [canon(eval(p, ns)) for p in j.get("probes") or ()]
        for m in j.get("import_all") or (): __import__(m)
    if buf.getvalue() != out: raise RuntimeError("a module prints when it is imported")
    res["trace"] = trace; return res
def guarded(j):
    try: return job(j)
    except BaseException as e: return {"ok": False, "error": traceback.format_exc(limit=-3)}
if len(sys.argv) > 1 and sys.argv[1] == "once":
    print(json.dumps(guarded(json.loads(sys.stdin.read())))); sys.exit(0)
for line in sys.stdin:
    j = json.loads(line); r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); data = json.dumps(guarded(j)).encode(); k = 0
        while k < len(data): k += os.write(w, data[k:])
        os._exit(0)
    os.close(w); chunks = []
    while True:
        b = os.read(r, 1 << 16)
        if not b: break
        chunks.append(b)
    os.close(r); os.waitpid(pid, 0); data = b"".join(chunks)
    sys.stdout.write((data.decode() if data else json.dumps({"ok": False, "error": "timeout or crash"})) + "\n"); sys.stdout.flush()
'''


def module_name(path):
    return path[:-3].replace("/", ".")


class Project:
    """files [(path, text)] written to a temporary directory for the duration of a with block."""
    def __init__(self, files): self.files = files

    def __enter__(self):
        self.root = tempfile.mkdtemp(prefix="lccode_"); made = set()
        for path, text in self.files:
            full = os.path.join(self.root, path); d = os.path.dirname(full)
            if d not in made: os.makedirs(d, exist_ok=True); made.add(d)
            with open(full, "w", encoding="utf-8") as f: f.write(text + "\n")
        return self

    def __exit__(self, *a): shutil.rmtree(self.root, ignore_errors=True)


def _job(root, query, files, import_all, timeout):
    return dict(root=root, setup=query["setup"], expr=query["expr"], mode=query["mode"], probes=query.get("probes") or [], trace=query.get("trace") or [],
                import_all=[module_name(p) for p, _ in files if p.endswith(".py")] if import_all else [], timeout=timeout)


class Server:
    def __init__(self): self.p = None

    def _start(self):
        self.p = subprocess.Popen([sys.executable, "-I", "-c", DRIVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.buf = b""

    def call(self, job):
        if self.p is None or self.p.poll() is not None: self._start()
        self.p.stdin.write((json.dumps(job) + "\n").encode())
        while b"\n" not in self.buf:
            ready, _, _ = select.select([self.p.stdout], [], [], job["timeout"] + 5)      # the child has its own alarm; this is the backstop
            data = os.read(self.p.stdout.fileno(), 1 << 16) if ready else b""
            if not data: self.close(); return dict(ok=False, error="server timeout or crash")
            self.buf += data
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def close(self):
        if self.p:
            self.p.kill(); self.p.wait(); self.p.stdin.close(); self.p.stdout.close(); self.p = None


_SERVERS = [Server(), Server()]


def close_servers():
    for s in _SERVERS: s.close()


def run(files, query, import_all=False, both=True, timeout=10):
    """query: {"setup": [import lines], "expr", "mode": eval | print | raises | exception, "probes": [exprs], "trace": [function names]}.
    -> {"ok", "value", "probes", "trace"} or {"ok": False, "error"}. both=True also demands the same result under a second hash seed."""
    with Project(files) as pr:
        j = _job(pr.root, query, files, import_all, timeout); a = _SERVERS[0].call(j)
        if not a["ok"] or not both: return a
        b = _SERVERS[1].call(j)
        if not b["ok"]: return b
        if (a["value"], a["probes"], a["trace"]) != (b["value"], b["probes"], b["trace"]): return dict(ok=False, error="non-deterministic")
        return a


def run_fresh(files, query, timeout=10):
    """The same evaluation in a brand-new interpreter (used by the tests)."""
    with Project(files) as pr:
        p = subprocess.run([sys.executable, "-I", "-c", DRIVER, "once"], input=json.dumps(_job(pr.root, query, files, False, timeout)), capture_output=True, text=True, timeout=timeout + 10)
        return json.loads(p.stdout) if p.stdout.strip() else dict(ok=False, error=p.stderr[-400:])
