"""One-shot handoff and wall-clock supervisor for this run only."""
import csv
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from support import ledger, write

OLD=Path("/tmp/service-261206")
TAG=b"PILOT_JOB_SLOT=271207"
def tagged(tag):
    for p in Path("/proc").glob("[0-9]*/environ"):
        try:
            if tag in p.read_bytes().split(b"\0"):
                yield int(p.parent.name)
        except OSError:
            pass


def cleanup():
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for pid in tagged(TAG):
            try:
                os.kill(pid,sig)
            except ProcessLookupError:
                pass
        time.sleep(1)


def ready():
    if not (OLD/"work/output/it3/done").is_file():
        return False
    if list(tagged(b"LOCAL_RUN_SLOT=26120645")):
        return False
    if (OLD/"work/output/it4/done").exists():
        raise RuntimeError("unexpected completed original fifth round")
    d=OLD/"work/output"
    assert (d/"adapters/it4/adapter_model.safetensors").stat().st_size>0
    for p in (d/"adapters/it4/train_info.json",d/"it3/memory.json"):
        json.loads(p.read_text())
    assert (d/"optimizer/optim.pt").stat().st_size>0
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,pci.bus_id,memory.free,memory.total","--format=csv,noheader,nounits"],text=True)
    selected={int(i):(bus,int(free),int(total)) for i,bus,free,total in csv.reader(raw.splitlines(),skipinitialspace=True) if int(i) in (4,5)}
    for i,end in ((4,"96:00.0"),(5,"B7:00.0")):
        bus,free,total=selected[i]
        assert bus.upper().endswith(end)
        if free < total * .90:
            return False
    return True


def main():
    lock=open("guard.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print("ARMED; waiting for fourth checkpoint and released physical GPUs 4/5",flush=True)
    while not ready():
        time.sleep(20)
    if Path("terminal.json").exists():
        raise SystemExit("already closed")
    if list(tagged(TAG)):
        raise RuntimeError("previous tagged process is still alive")
    if not Path("started").exists():
        Path("started").write_text(str(time.time()))
    start=float(Path("started").read_text())
    deadline=start+86400
    if time.time() >= start+23*3600:
        raise SystemExit("closeout window; monitor to finalize")
    baseline=int(subprocess.check_output(["du","-sx","-B1",str(Path.cwd().parent)]).split()[0])
    image=Path("../pilot.volume").stat()
    assert baseline-image.st_blocks*512+image.st_size+100_000_000<70_000_000_000
    assert os.path.ismount(Path.cwd()) and image.st_size==20_000_000_000
    ledger("preflight",project_allocated_baseline=baseline,volume_ceiling=image.st_size,start=start)
    env=dict(os.environ,PILOT_JOB_SLOT="271207")
    with open("logs/controller.log","a") as out:
        child=subprocess.Popen(["bash","startup.sh"],env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    status="incomplete"
    try:
        while child.poll() is None:
            left=deadline-time.time()
            if left<=12 or (time.time()>=start+23*3600 and not Path("train_finished.json").exists()):
                status="time budget; closeout"
                break
            try:
                child.wait(timeout=min(30,max(left-12,1)))
            except subprocess.TimeoutExpired:
                pass
        if child.returncode==0 and Path("pilot_report.md").is_file():
            status="complete"
    finally:
        cleanup()
    ledger("stopped",status=status,returncode=child.poll())
    write("terminal.json",{"status":status,"returncode":child.poll(),"elapsed_h":(time.time()-start)/3600})
    print(status,flush=True)
if __name__=="__main__":
    main()
