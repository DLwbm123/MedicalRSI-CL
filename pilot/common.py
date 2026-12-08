import collections
import json
import os
from pathlib import Path

from medicalrsi import config
from support import digest, write

ROOT = Path.cwd()
DATA = Path("cases/data")
UP = Path("reference")
PLAN = Path("setup/MedicalRSI_CL_Pilot_Protocol.json")
BENCHES = {"MedAgentBench":"v1","MedAgentBench-v2":"v2","MedAgentBench-v3":"v3"}


def rows(p):
    with Path(p).open() as f:
        for line in f:
            yield json.loads(line)


def stage(n):
    return DATA / "stages" / f"stage_{n:02d}"


def view(n, test=False):
    p = ROOT / "views" / (("test" if test else "train") + str(n))
    if (p / "split.json").exists():
        return p
    src = stage(n)
    rr = list(rows(src / ("evaluation/current.jsonl" if test else "train.jsonl")))
    keys = {(r["bench"],r["sample_id"]) for r in rr}
    assert len(keys) == len(rr) == (60 if test else 120)
    p.mkdir(parents=True, exist_ok=True)
    for bench,v in BENCHES.items():
        allrows = json.loads((UP / v / "tasks.json").read_text())
        subset = [r for r in allrows if (bench,r["id"]) in keys]
        write(p / v / "tasks.json", subset)
    if not (p/"funcs.json").exists():
        (p/"funcs.json").symlink_to((UP/"funcs.json").resolve())
    workflows = json.loads((src/"integration/workflows.json").read_text())
    write(p/"workflows.json", workflows)
    original = json.loads((src/"integration/split.json").read_text())
    part = "test" if test else "train"
    assert {tuple(k) for k in original[part]} == keys
    split = {"train":[], "test":[], "branch":{k:v for k,v in original["branch"].items() if tuple(k.split("|")) in keys}}
    split[part] = original[part]
    write(p/"split.json", split)
    return p


def configuration(n=1, test=False):
    cfg = config.load("setup/base.yaml")
    cfg.run_dir = "learn"
    cfg.env.data_dir = str(view(n, test))
    cfg.env.fhir_snapshot = "snapshot"
    cfg.env.fhir_url = "http://127.0.0.1:21444/fhir/"
    cfg.runtime.ports = [21441,21442]
    cfg.train.init_adapter = "initial"
    cfg.train.workflows_per_round = 6
    cfg.warmstart.data = str(DATA / "warmstart/stage_01.jsonl")
    cfg.warmstart.teacher_url = ""
    return cfg


def fingerprint(adapter, skills):
    files = {k:digest(Path("learn")/v["path"]) for k,v in skills.items()}
    return {"adapter":digest(adapter/"adapter_model.safetensors"),"adapter_config":digest(adapter/"adapter_config.json"),
            "skills":files,"routing":skills,"tools":digest(UP/"funcs.json")}

