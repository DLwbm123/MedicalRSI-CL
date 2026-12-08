import collections
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

from common import fingerprint, rows, stage
from guard import tagged
from support import digest, write

tag = b"PILOT_EXTRA_SLOT=271207"
result = Path("extra/result.json")
def read(path):
    return json.loads(Path(path).read_text())

def snapshot():
    adapter = Path("learn/adapters/it3")
    skills = read("learn/it2/memory.json")
    state = fingerprint(adapter, skills)
    mark = {"adapter":str(adapter), "skills":skills, "state":state, "round":2,
            "fingerprint":hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()}
    path = Path("extra/source.json")
    if path.exists() and read(path) != mark:
        raise RuntimeError("Midpoint state changed")
    write(path, mark)
    return mark

def run():
    lock = open("extra/lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if result.exists():
        return
    assert read("terminal.json")["status"]=="complete"
    assert read("train_finished.json")["protocol_hash"]==digest("protocol.lock.json")
    assert read("budget.json")["choice"]["k"]==2
    assert Path("pilot_report.md").is_file() and not list(tagged(tag))
    assert os.path.ismount(Path.cwd()) and shutil.disk_usage(".").free > 2_000_000_000
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=index,pci.bus_id,memory.free,memory.total","--format=csv,noheader,nounits"], text=True)
    cards = {int(i):(bus,int(free),int(total)) for i,bus,free,total in csv.reader(gpu.splitlines(),skipinitialspace=True)}
    for i,suffix in [(4,"96:00.0"),(5,"B7:00.0")]:
        bus,free,total = cards[i]
        assert bus.upper().endswith(suffix) and free > .9*total
    for port in [21441,21442,21444]:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",port))
    write("checkpoints/M1/state.json",snapshot())
    proc=subprocess.Popen([sys.executable,"evaluate_cell.py","M1","1"],env={**os.environ,"PILOT_EXTRA_SLOT":"271207"})
    try:
        if proc.wait(timeout=3600):
            raise RuntimeError("midpoint evaluation failed; inspect extra/run.log")
    finally:
        for sig in [signal.SIGTERM,signal.SIGKILL]:
            for pid in tagged(tag):
                try:
                    os.kill(pid,sig)
                except ProcessLookupError:
                    pass
            if sig==signal.SIGTERM:
                time.sleep(2)
    fixed={r["uid"] for r in rows(stage(1)/"evaluation/current.jsonl")}
    assert len(fixed)==60
    states={}
    for key in ["C1","M1","C2"]:
        d=Path("sealed_eval")/key/"T1"
        vals={}
        for name,sha in read(d/"manifest.json")["outputs"].items():
            assert digest(d/name)==sha
            r=read(d/name)
            vals[r["uid"]]=r["outcome"]
        assert set(vals)==fixed
        states[key]=vals
    paired={}
    for left,right in [("C1","M1"),("M1","C2"),("C1","C2")]:
        flips=collections.Counter((states[left][i],states[right][i]) for i in fixed)
        n=sum(flips[a,b] for a in [0,1] for b in [0,1])
        paired[f"{left}-{right}"]={"N":n,"missing":60-n,"lost":flips[1,0],"gained":flips[0,1],
                                  "net_forgetting":(flips[1,0]-flips[0,1])/n if n else None}
    with open("extra/paired.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["uid","C1","M1","C2"])
        for uid in sorted(fixed):
            w.writerow([uid,*(states[key][uid] for key in ["C1","M1","C2"])])
    triples=collections.Counter(tuple(states[k][i] for k in ["C1","M1","C2"]) for i in fixed)
    write(result,{"scope":"post-hoc frozen T1 midpoint","pairs":paired,
                 "triple_valid":sum(v for k,v in triples.items() if None not in k),
                 "lost_then_recovered":triples[1,0,1],"lost_and_still_lost":triples[1,0,0],
                 "first_lost_after_midpoint":triples[1,1,0]})

if __name__=="__main__":
    if sys.argv[1:]==["--pin"]:
        snapshot()
    else:
        run()
