import os, signal, subprocess, sys, time, shutil
from pathlib import Path

def supervise(cmd, end):
    if end <= time.monotonic():
        return "skipped"
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        code = proc.wait(timeout=max(0.,end-time.monotonic()))
        return "ok" if code == 0 else f"exit-{code}"
    except subprocess.TimeoutExpired:
        return "timeout"
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=15)

def snapshot(src, dest, validate):
    validate(src)
    temp = Path(dest).with_suffix(".partial")
    shutil.copyfile(src, temp)
    validate(temp)
    os.replace(temp, dest)

def caps(seconds):
    if seconds >= 13200: return 184000,104000,500000
    if seconds >= 9600: return 153000,78000,405000
    return 128000,58000,320000
