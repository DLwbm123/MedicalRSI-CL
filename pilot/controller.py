import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, DATA, UP, PLAN, configuration, stage, rows, fingerprint
from support import digest, ledger, write
from medicalrsi import coevolve, warmstart, config

START = float(Path("started").read_text())
def elapsed():
    return (time.time()-START)/3600


def safe(need=0):
    if elapsed() >= 23 or shutil.disk_usage(".").free < max(1_000_000_000,need):
        raise RuntimeError("insufficient time or disk reservation")
    if shutil.disk_usage(ROOT.parent).free < 2_000_000_000:
        raise RuntimeError("backing filesystem low")
    if not os.path.ismount(ROOT) or Path("../pilot.volume").stat().st_size > 48_000_000_000:
        raise RuntimeError("storage cap unavailable")


def lock():
    safe(12_000_000_000 if not Path("protocol.lock.json").exists() else 1_000_000_000)
    if Path("protocol.lock.json").exists():
        return
    base = Path("/tmp/service-261206")
    cfg = configuration()
    input_files = [PLAN,Path("setup/MedicalRSI_CL_Codex_Pilot_Plan.md"),DATA/"warmstart/stage_01.jsonl",UP/"split.json",UP/"workflows.json",UP/"funcs.json"]
    for n in [1,2]:
        input_files.extend(stage(n)/f for f in ["train.jsonl","evaluation/current.jsonl","integration/split.json","integration/workflows.json"])
    for path in [UP/"v1",UP/"v2",UP/"v3",Path("weights"),Path("snapshot"),Path("setup/medicalrsi")]:
        input_files.extend(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    input_files.extend(Path(".").glob("*.py"))
    input_files.extend([Path("setup/base.yaml"),Path("startup.sh")])
    warm=list(rows(DATA/"warmstart/stage_01.jsonl"))
    order=json.loads((stage(1)/"integration/workflows.json").read_text())["train_order"]
    assert len(warm)==43 and {r["workflow"] for r in warm}==set(order)
    assert cfg.runtime.gpus==[4,5] and cfg.train.steps==2 and cfg.train.candidates==8 and cfg.warmstart.batch==16
    all_train=set()
    all_test=set()
    for n in [1,2]:
        ks={r["uid"] for r in rows(stage(n)/"train.jsonl")}
        ts={r["uid"] for r in rows(stage(n)/"evaluation/current.jsonl")}
        assert len(ks)==120 and len(ts)==60 and not (ks & all_train or ts & all_test)
        all_train.update(ks)
        all_test.update(ts)
    assert not all_train & all_test
    for p in (21441,21442,21444):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",p))
    versions=subprocess.check_output([sys.executable,"-m","pip","list","--format=json"],text=True) if shutil.which("pip") and __import__("importlib.util").util.find_spec("pip") else None
    if not versions:
        import importlib.metadata as md
        versions=json.dumps(sorted((x.metadata["Name"],x.version) for x in md.distributions() if x.metadata["Name"]))
    Path("environment.json").write_text(versions)
    private=Path("setup")
    write("protocol.lock.json",{"spec":json.loads(PLAN.read_text()),"resolved":config.dump(cfg),
          "ci":"conservative paired Clopper-Pearson Bonferroni; R exact2x2 unavailable at preflight",
          "requested_gpu":subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,pci.bus_id","--format=csv,noheader"],text=True).splitlines()[4:6],
          "actual_byte_cap":Path("../pilot.volume").stat().st_size,"files":{str(p):digest(p) for p in input_files},
          "environment":digest("environment.json"),"start":START,"optional_cell":"defer C0T2 to end, choose at resource gate",
          "rng":"stable SHA256 via support.seed; per-stage/round/rank RL seed; shared SFT epoch shuffle 20261207",
          "upstream_commit":"f3584ea1cd2919add8ae40c7738d25022e74b07a"})
    assert not Path("initial").exists() and not Path("learn").exists()


def snapshot(cp,adapter,round_id):
    p=Path("checkpoints")/cp
    if (p/"state.json").exists():
        return
    p.mkdir(parents=True,exist_ok=True)
    skills=json.loads((Path("learn")/f"it{round_id}"/"memory.json").read_text()) if round_id>=0 else {}
    state=fingerprint(adapter,skills)
    extra={}
    if cp=="C1":
        opt=Path("learn/optimizer/optim.pt")
        if opt.is_file():
            safe(opt.stat().st_size+1_000_000_000)
            shutil.copyfile(opt,p/"optimizer.tmp")
            (p/"optimizer.tmp").replace(p/"optim.pt")
            extra["optimizer_sha256"]=digest(p/"optim.pt")
        else:
            extra["optimizer"]="absent; no effective update"
    write(p/"state.json",{"adapter":str(adapter),"skills":skills,"state":state,"round":round_id,
          "fingerprint":hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest(),**extra})
    write("checkpoints/manifest.json",{q.parent.name:digest(q) for q in Path("checkpoints").glob("C*/state.json")})


def cell(cp,n):
    mark=Path("receipts")/(cp+"_T"+str(n)+".json")
    if mark.exists():
        return json.loads(mark.read_text())["hours"]
    safe()
    start=time.time()
    subprocess.run([sys.executable,"evaluate_cell.py",cp,str(n)],check=True)
    hours=(time.time()-start)/3600
    write(mark,{"episodes":60,"hours":hours})
    ledger("evaluation",checkpoint=cp,test=n,episodes=60,hours=hours)
    return hours


def numeric_delta(a,b):
    import torch
    from safetensors import safe_open
    sq=0.
    with safe_open(a,framework="pt") as x, safe_open(b,framework="pt") as y:
        assert x.keys()==y.keys()
        for k in x.keys():
            delta=x.get_tensor(k).float()-y.get_tensor(k).float()
            sq+=torch.sum(delta.double().square()).item()
    return sq**0.5


def train_round(n,t):
    marker=Path("receipts")/f"round{t}.json"
    if marker.exists():
        return json.loads(marker.read_text())["hours"]
    safe(5_500_000_000)
    start=time.time()
    cfg=configuration(n)
    cfg.train.rounds=t+1
    os.environ.update(STAGE=str(n),ROUND=str(t))
    d=Path("learn")/f"it{t}"
    if not (d/"done").exists():
        coevolve.train(cfg)
    assert (d/"done").is_file()
    orig=Path("learn/adapters")/f"it{t}"
    new=Path("learn/adapters")/f"it{t+1}"
    info=json.loads((new/"train_info.json").read_text())
    keys=set()
    for p in d.glob("alone_*.jsonl"):
        if "_rerun_" not in p.name:
            keys.update((p.stem[len("alone_"):],r["sample_id"]) for r in rows(p))
    assert keys=={(r["bench"],r["sample_id"]) for r in rows(stage(n)/"train.jsonl")}
    steps=info.get("steps",0)
    counts={"solver_episodes":0,"solver_tokens":0,"tool_calls":0,"improver_generations":0,"improver_tokens":0}
    for path in d.rglob("*.jsonl"):
        for row in rows(path):
            if "sample_id" in row and "job" in row and "solved" in row:
                counts["solver_episodes"]+=1
                counts["solver_tokens"]+=row.get("completion_tokens",0)
                counts["tool_calls"]+=sum(h["role"]=="agent" and (h.get("content") or "").startswith(("GET","POST")) for h in row.get("history",[]))
            elif "request_seed" in row and "key" in row:
                counts["improver_generations"]+=1
                counts["improver_tokens"]+=row.get("tokens") or 0
    h=(time.time()-start)/3600
    metrics=next(r for r in rows("learn/metrics.jsonl") if r["round"]==t)
    rec={"stage":n,"round":t,"hours":h,"source_round_hours":metrics["minutes"]/60,
         "actual_steps":steps,"role_tokens":info.get("role_tokens",{}),"metrics":metrics,
         "task_ids":sorted(keys),"numeric_delta_l2":numeric_delta(orig/"adapter_model.safetensors",new/"adapter_model.safetensors"),**counts}
    # Include accounting, parameter check and writes in the resource estimate.
    rec["hours"]=max((time.time()-start)/3600,rec["source_round_hours"])
    write(marker,rec)
    ledger("round",**rec)
    return rec["hours"]


def main():
    lock()
    Path("learn").mkdir(exist_ok=True)
    safe()
    if not Path("initial/train_info.json").is_file():
        if Path("initial").exists():
            raise RuntimeError("incomplete warm-start adapter; inspect before recovery")
        os.environ.update(STAGE="0",ROUND="0")
        warmstart.train(configuration())
    info=json.loads(Path("initial/train_info.json").read_text())
    assert info["steps"]==9 and info["examples"]==43
    snapshot("C0",Path("initial"),-1)
    e=cell("C0",1)
    r=train_round(1,0)
    mark=Path("budget.json")
    if not mark.exists():
        used=elapsed()
        choice=None
        for k,optional in [(2,True),(2,False),(1,True),(1,False)]:
            projection=used+(2*k-1)*max(1.30*r,3.60)+(4+int(optional))*1.5*e+max(0.5,e)
            if projection<=22:
                choice={"k":k,"optional":optional,"projected_h":projection}
                break
        write(mark,{"elapsed_h":used,"r1_h":r,"e0_h":e,"choice":choice})
    choice=json.loads(mark.read_text())["choice"]
    if not choice:
        raise RuntimeError("budget gate: even 1+1 and core evaluation would exceed 22 h")
    k=choice["k"]
    if k==2:
        train_round(1,1)
    snapshot("C1",Path("learn/adapters")/f"it{k}",k-1)
    cell("C1",1)
    cell("C1",2)
    for t in range(k,2*k):
        train_round(2,t)
    snapshot("C2",Path("learn/adapters")/f"it{2*k}",2*k-1)
    cell("C2",1)
    cell("C2",2)
    if choice["optional"]:
        cell("C0",2)
    write("train_finished.json",{"closed":True,"protocol_hash":digest("protocol.lock.json"),"k":k})
    subprocess.run([sys.executable,"report.py"],check=True)
    ledger("complete")

if __name__=="__main__":
    main()
