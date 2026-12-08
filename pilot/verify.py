"""Run before dispatch on the server; no model, FHIR connection, or accelerator."""
import contextlib
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import common
import evaluate_cell
import guard
import report
from medicalrsi.envs import make_env
from medicalrsi.envs.medagentbench import MedAgentBench
from medicalrsi.llm import Servers
from support import digest, seed, solver_seed, write

base=Path.cwd()
for p in [*base.glob("*.py"),*(base/"setup/medicalrsi").rglob("*.py")]:
    compile(p.read_text(),p.name,"exec")
assert not guard.ready() or (guard.OLD/"work/output/it3/done").exists()
with tempfile.TemporaryDirectory(dir=base/"tmp") as td:
    os.chdir(td)
    for f in ["reference","cases","setup"]:
        Path(f).symlink_to(base/f)
    common.ROOT=Path(td)
    for n in (1,2):
        for is_test,qty in ((False,120),(True,60)):
            env=make_env(common.configuration(n,is_test))
            part="test" if is_test else "train"
            assert len(env.split()[part])==qty
            assert sum(len(dict_) for dict_ in env.tasks.values())==qty
            assert not env.split()["train" if is_test else "test"]
    assert solver_seed("x",{"job":"frozen|a","sample_id":"1"})==seed("x/1",0)
    assert solver_seed("x",{"job":"frozen|a","sample_id":"1","retry":1})!=seed("x/1",0)
    p=Path("fake")
    p.mkdir()
    for f in ["adapter_model.safetensors","adapter_config.json"]:
        (p/f).write_text("fixture")
    state=common.fingerprint(p,{})
    calls=[]
    def attempt(self,b,job,url,sampling,deadline):
        calls.append((b,job["sample_id"]))
        return dict(job,solved=job["sample_id"].endswith("_1"),status="completed",error=None,history=[],process={"score":0})
    with contextlib.ExitStack() as mocks:
        for obj,k,fn in [(Servers,"start",lambda *_:None),(Servers,"stop",lambda *_:None),(Servers,"load_adapter",lambda *_:None),
                         (MedAgentBench,"start",lambda *_:None),(MedAgentBench,"attempt",attempt)]:
            mocks.enter_context(patch.object(obj,k,fn))
        for cp in ("C0","C1","C2"):
            write(Path("checkpoints")/cp/"state.json",{"adapter":"fake","skills":{},"state":state,"fingerprint":"fixture"})
            for n in (1,2):
                evaluate_cell.main(cp,n)
    assert len(calls)==360 and len(set(calls))==120
    write("protocol.lock.json",{})
    write("train_finished.json",{"closed":True,"k":2,"protocol_hash":digest("protocol.lock.json")})
    report.main()
    assert json.loads(Path("statistics.json").read_text())["effects"]["F1"]["N"]==60
    assert len(Path("case_results.jsonl").read_text().splitlines())==360
    os.chdir(base)
print("PASS: 2x120 training / 2x60 fixed test; sealed six-cell mock / paired report, server CPU only")
